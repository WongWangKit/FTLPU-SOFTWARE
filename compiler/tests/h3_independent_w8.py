"""Requantize W1 halves from BF16 and audit a paired S320 Kernel without scheduling."""
import argparse
import json
from pathlib import Path
import re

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
    for name in ("weights", "kernel", "out"):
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
    kernel = args.kernel.read_text(encoding="utf8")
    paths = re.findall(r"ftlpu.logical_inputs = (\[.*?\])", kernel)
    if len(paths) != 1 or "ftlpu.experimental_vxm_" in kernel or "ftlpu.rhs_independent_halves" in kernel:
        raise ValueError("expected the original unmarked Kernel")
    input_file, old_file, w2_file = map(Path, json.loads(paths[0]))
    scale_lists = list(re.finditer(r"rhs_block_scales = array<f32:\s*([^>]+)>", kernel))
    if len(scale_lists) != 2:
        raise ValueError("expected exactly two W8 projections")
    store = SafeTensorFile(src)
    prefix = "transformer_blocks.0.ff."
    spec = (store, prefix+"net.0.proj.weight", (28672, 5376), 320)
    first, split = Projection(*spec), HalfProjection(*spec)
    last = Projection(store, prefix+"net.2.weight", (5376, 14336), 320)
    for path, layer, scales in zip((old_file, w2_file), (first, last), scale_lists):
        codes, expected = materialize(layer)
        if (not np.array_equal(np.fromfile(path, dtype="i1"), codes.ravel()) or
                not np.array_equal(expected, np.fromstring(scales[1], dtype="f4", sep=","))):
            raise ValueError("source Q8 codes or scales differ from BF16 quantization")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dest = out/"ffn.w1.weight.i8"
    codes, scales = materialize(split)
    old = np.memmap(old_file, "i1", "r", shape=codes.shape)
    if len(scales) != 1530 or not np.array_equal(codes[:, :14080], old[:, :14080]):
        raise ValueError("misaligned independent stripes")
    codes.tofile(dest)
    start, end = scale_lists[0].span()
    amended = "ftlpu.rhs_independent_halves, rhs_block_scales = array<f32: " + ", ".join(
        f"{s:.9e}" for s in scales) + ">"
    text = (kernel[:start] + amended + kernel[end:]).replace(json.dumps(str(old_file)), json.dumps(dest.as_posix()))
    if dest.as_posix() not in text:
        raise ValueError("unresolved independent weights")
    (out/"kernel.mlir").write_text(text, encoding="utf8")
    audit = dict(revision=prov["revision"], subset=prov["subset_sha256"], input=file_hash(input_file),
                 original=file_hash(old_file), independent=file_hash(dest), w2=file_hash(w2_file),
                 codes_changed=int(np.count_nonzero(old != codes)), reductions={"ffn.w1": None, "ffn.w2": 3840},
                 reference={}, rtol=.008, atol=.00002, limit_relative_l2=.001)
    x = torch.from_numpy((np.fromfile(input_file, "<u2").astype("<u4") << 16).view("<f4").reshape(320, 5376))
    print("Kernel and W8 inputs ready", flush=True)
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
