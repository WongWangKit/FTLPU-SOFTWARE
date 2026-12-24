"""Compute CPU-only references for the two H3 S320 W1 quantization contracts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from minimax_h3_fl2va_ffn_test import Projection, SafeTensorFile, file_hash, ordered_projection, compare
from minimax_h3_packed_swiglu import hardware_swiglu
from wan_weight_quantization import quantize, dequantized_nk


class HalfProjection(Projection):
    def stripes(self):
        half = len(self.bits) // 2
        for offset in (0, half):
            for start in range(offset, offset + half, self.tile):
                end = min(start + self.tile, offset + half)
                w = (self.bits[start:end].astype("<u4") << 16).view("<f4")
                yield start, w, *quantize(w, self.tile)


def materialize(layer):
    n, k = layer.bits.shape
    codes = np.empty((k, n), dtype=np.int8)
    scales = []
    for start, _, c, s in layer.stripes():
        codes[:, start:start+c.shape[1]] = c
        scales.append(s)
    return codes, np.concatenate(scales).flatten()


def project(layer, inputs, page, native):
    out = []
    for _, weight, codes, scales in layer.stripes():
        if native:
            w = dequantized_nk(codes, scales, layer.tile).T.contiguous().numpy()
            acc = ordered_projection(inputs.numpy(), w, layer.tile, page, native_lanes=16)
            out.append(torch.from_numpy(acc).bfloat16().float())
        else:
            out.append(F.linear(inputs, torch.from_numpy(weight)))
    return torch.cat(out, dim=1)


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "input", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(1)
    prov = json.loads((args.weights/"provenance.json").read_bytes())
    src = args.weights/"model.safetensors"
    if (prov["revision"] != "12253298adb81e36757eabebb81d2ba1c0cc70cc" or
            prov["repo"] != "MiniMaxAI/MiniMax-H3" or prov["layer"] != 0 or
            file_hash(src) != prov["subset_sha256"] or
            prov["subset_sha256"] != "f4fee6e55c9168e95d2d3c55f42b9b763af22b0f9dbed93b2cac172afb067b85"):
        raise ValueError("unexpected H3 BF16 checkpoint")
    input_file = args.input
    if input_file.stat().st_size != 320 * 5376 * 2:
        raise ValueError("expected the S320 BF16 input")
    store = SafeTensorFile(src)
    prefix = "transformer_blocks.0.ff."
    spec = (store, prefix+"net.0.proj.weight", (28672, 5376), 320)
    first, split = Projection(*spec), HalfProjection(*spec)
    last = Projection(store, prefix+"net.2.weight", (5376, 14336), 320)
    # Hash KN bytes directly. A reference must not generate the frontend's
    # weights or edit its IR, even when reproducing a historical baseline.
    old, _ = materialize(first)
    codes, scales = materialize(split)
    if len(scales) != 1530 or not np.array_equal(codes[:, :14080], old[:, :14080]):
        raise ValueError("misaligned independent stripes")
    audit = dict(revision=prov["revision"], subset=prov["subset_sha256"], input=file_hash(input_file),
                 original=hashlib.sha256(old).hexdigest(), independent=hashlib.sha256(codes).hexdigest(),
                 w2=hashlib.sha256(materialize(last)[0]).hexdigest(),
                 silu_algorithm={"native_order_w8": "direct_sigmoid", "original_w8": "stable"},
                 codes_changed=int(np.count_nonzero(old != codes)), reductions={"ffn.w1": None, "ffn.w2": 3840},
                 reference={}, rtol=.008, atol=.00002, limit_relative_l2=.001)
    x = torch.from_numpy((np.fromfile(input_file, "<u2").astype("<u4") << 16).view("<f4").reshape(320, 5376))
    if not torch.isfinite(x).all():
        raise ValueError("non-finite BF16 input")
    del old, codes
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    print("CPU reference inputs verified", flush=True)
    # Diagnostic BF16 path using the same official weights and PyTorch BF16 operations.
    # Use the same 320-row output stripes as the original checkpoint baseline.
    def bf16_linear(layer, values):
        parts = []
        for start in range(0, len(layer.bits), layer.tile):
            raw = layer.bits[start:start+layer.tile].copy()
            parts.append(F.linear(values, torch.from_numpy(raw.view("<i2")).view(torch.bfloat16)))
        return torch.cat(parts, dim=1)

    up, gate = bf16_linear(first, x.bfloat16()).chunk(2, dim=1)
    bf = bf16_linear(last, F.silu(gate)*up)
    bf.view(torch.int16).numpy().tofile(out/"checkpoint.bf16")
    bf_ref = bf.float().numpy().ravel()
    audit["pytorch"] = str(torch.__version__)
    audit["bf16_sha256"] = file_hash(out/"checkpoint.bf16")
    for label, source in (("checkpoint_fp32", first), ("native_order_w8", split), ("original_w8", first)):
        native = label != "checkpoint_fp32"
        up, gate = project(source, x, None, native).chunk(2, dim=1)
        if label == "native_order_w8":
            from native_vector_reference import native_exp, native_reciprocal
            g = gate.numpy()
            active = torch.from_numpy(g * native_reciprocal(np.float32(1) + native_exp(-g))
                                      + np.float32(0)).bfloat16().float()
            y = (up * active).bfloat16().float()
        else:
            y = hardware_swiglu(up, gate, native=True) if native else F.silu(gate)*up
        result = project(last, y, 3840, native).numpy().ravel()
        if not np.isfinite(result).all():
            raise ValueError(label)
        path = out/(label+".f32")
        result.tofile(path)
        if not native:
            ref = result
        if label == "native_order_w8":
            independent = result
        audit["reference"][label] = dict(
            sha256=file_hash(path),
            vs_checkpoint=compare(result, ref, .008, .00002),
            vs_bf16=compare(result, bf_ref, .008, .00002))
        print(label, file_hash(path), flush=True)
    audit["changed_output_bits"] = int(np.count_nonzero(independent.view("u4") != result.view("u4")))
    audit["vs_original"] = compare(independent, result, .008, .00002)
    (out/"audit.json").write_text(json.dumps(audit, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
