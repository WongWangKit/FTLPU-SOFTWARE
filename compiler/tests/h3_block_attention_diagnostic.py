"""Diagnose W8 attention differences on the CPU. No inputs for the device are generated.

Freeze the input to Joint Attention. Recheck the native path through the full
FP32 O, then vary one arithmetic boundary at a time as a sensitivity test.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from block_weight_quantization import dequantized_nk, quantize
from h3_block_inputs import SHARD, SHAPE, digest, require, verify_shard
from h3_block_link import load
from h3_block_reference import Dot, matrix, native_norm, native_softmax, rne, rotate, score, widen


@torch.no_grad()
def diagnose(args):
    torch.set_num_threads(3)
    fixture = load(args.fixture / "manifest.json")
    weights = args.weights / SHARD
    require(verify_shard(weights) == fixture["checkpoint"], "block identity")
    ref = load(args.reference / "reference.json")
    require(ref["library"] == digest(args.library), "native reference build")
    dot = Dot(args.library)
    ingress = args.reference / "native-msa.bin"
    output = args.reference / "native-attention.bin"
    pos = args.fixture / "positions.f32"
    require(
        digest(ingress) == ref["outputs"]["native"]["msa"]
        and digest(output) == ref["outputs"]["native"]["attention"]
        and digest(pos) == fixture["files"][pos.name]["sha256"],
        "wrong boundary",
    )
    a = widen(np.fromfile(ingress, "<u2")).reshape(SHAPE)
    positions = np.fromfile(pos, "<f4").reshape(-1, 3)
    expected = np.fromfile(output, "<f4").reshape(SHAPE)

    # Retain at most one attention weight, independent of the full shard size.
    with weights.open("rb") as f:
        header_size = int.from_bytes(f.read(8), "little")
        index = json.loads(f.read(header_size))

    def get(name):
        key = "transformer_blocks.0.attn." + name + ".weight"
        entry = index[key]
        begin, end = entry["data_offsets"]
        require(entry["dtype"] == "BF16" and 0 < end - begin <= 5376 * 7168 * 2, key)
        data = bytearray(end - begin)
        with weights.open("rb") as f:
            f.seek(8 + header_size + begin)
            require(f.readinto(data) == len(data), key)
        require(hashlib.sha256(data).hexdigest() == fixture["checkpoint"][key], key)
        return torch.frombuffer(data, dtype=torch.bfloat16).reshape(entry["shape"])

    def w8(name):
        # The CPU comparator uses the contiguous output-major checkpoint layout.
        return np.concatenate(
            [
                dequantized_nk(*quantize(z.float().numpy(), 320), 320).numpy()
                for z in get(name).split(320, dim=0)
            ]
        )

    def tensor(x):
        return torch.from_numpy(x).bfloat16()

    def linear(x, w):
        return F.linear(tensor(x), tensor(w).contiguous()).float().numpy()

    def normalize(x, gain):
        return F.rms_norm(tensor(x), (x.shape[-1],), gain, eps=1.0e-5).float().numpy()

    fixed, other, within = {}, {}, {}
    for j in "qkv":
        w = w8("to_" + j)
        x = rne(matrix(dot, a, w.T)).reshape(320, 56, 128)
        y = linear(a, w).reshape(x.shape)
        within[j + "_projection"] = score(x, y)
        if j != "v":
            gain = get("norm_" + j)
            n = rne(native_norm(x, gain.float().numpy(), 1e-5, 320))
            within[j + "_norm_fixed_input"] = score(n, normalize(x, gain))
            x = rotate(n, positions, 16, 10000.0, True)
            y = rotate(normalize(y, gain), positions, 16, 10000.0, True)
        fixed[j], other[j] = x, y
    del w
    q, k, v = [fixed[j].transpose(1, 0, 2) for j in "qkv"]
    scale = np.float32(128**-0.5)
    logits = np.stack([matrix(dot, l, r.T) for l, r in zip(q, k, strict=True)]) * scale
    prob = np.stack([native_softmax(s, 320) for s in logits])
    native_p = rne(prob)

    def pv(p):
        require(np.array_equal(p, rne(p)), "PV expects BF16")
        return rne(np.stack([matrix(dot, l, r) for l, r in zip(p, v, strict=True)]))

    native_y = pv(native_p)

    def stack(y):
        return np.ascontiguousarray(y.transpose(1, 0, 2).reshape(320, -1))

    out = w8("to_out.0")
    exact = matrix(dot, stack(native_y), out.T)
    require(np.array_equal(exact.view("u4"), expected.view("u4")), "wrong native O")
    raw = rne(exact)

    def sdpa(triplet):
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            values = [tensor(triplet[j]).transpose(0, 1)[None] for j in "qkv"]
            return F.scaled_dot_product_attention(*values)[0].float().numpy()

    fp_logits = torch.bmm(torch.from_numpy(q), torch.from_numpy(k).transpose(-1, -2)).numpy() * scale
    fp_prob = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    within["qk_fixed_input"] = score(logits, fp_logits)
    within["softmax_fixed_logits"] = score(prob, fp_prob)
    within["rounded_softmax_fixed_logits"] = score(native_p, rne(fp_prob))

    def fp_pv(p):
        return rne(torch.bmm(torch.from_numpy(p), torch.from_numpy(v)).numpy())

    def native_o(y):
        return rne(matrix(dot, stack(y), out.T))

    def versus(changed):
        return dict(context=score(native_y, changed), output=score(raw, native_o(changed)))

    local = score(raw, linear(stack(sdpa(other)), out))
    official = load(args.isolated)["local_native_vs_torch_w8"]["attention"]
    require(
        all(abs(x - official[k]) < 1e-12 for k, x in local.items()),
        f"Diffusers mismatch {local} vs {official}",
    )

    results = {}
    results["fp32_qk"] = versus(pv(rne(np.stack([native_softmax(s, 320) for s in fp_logits]))))
    results["torch_softmax"] = versus(pv(rne(fp_prob)))
    results["fp32_pv_same_bf16_p"] = versus(fp_pv(native_p))
    results["fp32_pv_with_unrounded_p"] = versus(fp_pv(prob))
    results["torch_sdpa_same_qkv"] = versus(sdpa(fixed))
    results["torch_qkv_and_sdpa"] = versus(sdpa(other))
    within["o_fixed_input"] = score(raw, linear(stack(native_y), out))
    report = dict(
        input=digest(ingress),
        output=digest(output),
        local=local,
        primitive=within,
        changes_from_native=results,
        scope="CPU only, comparisons on a fixed native input. The effects are not additive.",
    )
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print("local", local, flush=True)
    for k, v in results.items():
        print(k, v["output"]["relative_l2"], v["output"]["outside"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "fixture", "reference", "library", "isolated", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    diagnose(p.parse_args())
