"""Independent S320 layer-zero arithmetic. Never consumes a CModel output.

The primary reference follows the native MXM and VXM rounding contract.
The BF16 and W8 CPU baselines separate quantization from arithmetic order.
The original transposed W8 view is kept as a separate diagnostic. The
contiguous W8 check uses the checkpoint's output-major weight layout.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from block_weight_quantization import quantize, dequantized_nk
from h3_block_inputs import (
    SHARD,
    SHAPE,
    REVISION,
    NAMES,
    conditions,
    digest,
    open_shard,
    require,
    verify_shard,
)
from h3_ffn_long_reference import Dot, bf16, widen
from h3_ffn_reference_dot_test import project as integer_project, units
from minimax_h3_joint_attention_test import rotate
from native_attention_reference import native_softmax
from native_vector_reference import native_exp, native_reciprocal
from resident_multi_axis_norm_test import native_norm


def rne(x):
    return widen(bf16(x))


def matrix(dot, x, w, page=0):
    # The full output projection, prior to its explicit cast, is FP32.
    x, w = np.ascontiguousarray(x), np.ascontiguousarray(w)
    m, k = x.shape
    n = w.shape[1]
    require(k == w.shape[0], "inconsistent dot dimensions")
    width = page or ((k + 319) // 320) * 320
    y = np.empty((m, n), np.float32)
    require(dot.dot(x, w, y, m, k, n, width) == 0 and np.isfinite(y).all(), "native dot")

    # An integer implementation independently verifies the dot endpoints.
    def decode(v):
        return [units(int(b) >> 16, 7) for b in v.view("u4")]

    for row, col in ((0, 0), (-1, -1)):
        ref = integer_project(decode(x[row]), decode(w[:, col]), width)
        require(ref == int(y.view("u4")[row, col]), "integer dot cross-check")
    return y


def score(value, target):
    a, b = value.astype(np.float64), target.astype(np.float64)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), "bad reference")
    delta = np.abs(a - b)
    return dict(
        count=a.size,
        max_abs=float(delta.max()),
        relative_l2=float(np.linalg.norm(delta) / np.linalg.norm(b)),
        exact_mismatches=int(np.count_nonzero(value.view("u4") != target.view("u4"))),
        outside=int(np.count_nonzero(delta > 2.0e-5 + 0.008 * np.abs(b))),
    )


def run(args):
    torch.set_num_threads(3)
    meta = json.loads((args.fixture / "manifest.json").read_bytes())
    require(meta["revision"] == REVISION, "revision")
    require(verify_shard(args.weights / SHARD) == meta["checkpoint"], "source checksum")
    for file, desc in meta["files"].items():
        require(digest(args.fixture / file) == desc["sha256"], file)
    dot = Dot(args.library)
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(
        revision=REVISION,
        input=meta["files"]["hidden.bf16"]["sha256"],
        quantization={},
        outputs={},
        library=digest(args.library),
        torch=torch.__version__,
        thresholds=dict(atol=2.0e-5, rtol=0.008, relative_l2=0.001),
        w2_k=[3840, 3840, 3840, 2816],
    )
    x = widen(np.fromfile(args.fixture / "hidden.bf16", "<u2")).reshape(SHAPE)
    pos = np.fromfile(args.fixture / "positions.f32", "<f4").reshape(320, 3)
    with open_shard(str(args.weights / SHARD), framework="pt") as src:
        state = {name: src.get_tensor(name) for name in meta["checkpoint"]}

    def w(name):
        return state["transformer_blocks.0." + name + ".weight"]

    _, table = conditions(state, torch.tensor([0.0], dtype=torch.float32))
    idx = torch.tensor([1] * 32 + [2] * 32 + [0] * 256)
    require(
        np.array_equal(idx.numpy(), np.fromfile(args.fixture / "adaln_indices.i64", "<i8")), "modality index"
    )
    cond = {}
    for key, rows in zip(NAMES, table[idx].unbind(1)):
        cond[key] = 1 + rows if key.startswith("scale") else rows
        f = ("one_plus_" if key.startswith("scale") else "") + key + ".bf16"
        require(
            np.array_equal(bf16(cond[key].float().numpy()).ravel(), np.fromfile(args.fixture / f, "<u2")), key
        )

    def c(key):
        return cond[key].float().numpy()

    def norm(t, name, gain):
        g = w(gain).float().numpy()
        z = rne(native_norm(t, g, 1.0e-5, 320))
        return rne(rne(z * c("scale_" + name)) + c("shift_" + name))

    def residual(t, y, name):
        return rne(t + rne(c("gate_" + name) * rne(y)))

    # All three references carry their own activations from input through residual 2.
    def linear(t, name, kind, page=0):
        full = w(name)
        if kind == "bf16":
            return F.linear(t, full)
        # Up and Gate have independent scale grids. Never quantize across their boundary.
        halves = full.chunk(2) if name == "ff.net.0.proj" else (full,)
        result, hashes = [], []
        for part in halves:
            columns = []
            for j in range(0, part.shape[0], 320):
                codes, scale = quantize(part[j : j + 320].float().numpy(), 320)
                weights = dequantized_nk(codes, scale, 320)
                if kind == "native":
                    y = matrix(dot, t, weights.T.numpy(), page)
                else:
                    view = weights.bfloat16()
                    if kind == "w8_contiguous":
                        view = view.contiguous()
                    y = F.linear(t, view)
                columns.append(y)
                hashes.append(hashlib.sha256(codes.tobytes() + scale.tobytes()).hexdigest())
            result.extend(columns)
        if kind == "native":
            report["quantization"][name] = dict(
                stripes=len(hashes), digest=hashlib.sha256("".join(hashes).encode()).hexdigest()
            )
            return np.concatenate(result, axis=1)
        return torch.cat(result, dim=1)

    def save(name, value, kind="native"):
        if kind != "native":
            value = value.float().numpy()
        require(value.shape == SHAPE and np.isfinite(value).all(), name)
        path = args.out / (kind + "-" + name + ".bin")
        (value if name == "attention" and kind == "native" else bf16(value)).tofile(path)
        report["outputs"].setdefault(kind, {})[name] = digest(path)
        print(kind, name, digest(path), flush=True)
        return value

    a = save("msa", norm(x, "msa", "norm1"))
    heads = {}
    for key in "qkv":
        h = rne(linear(a, "attn.to_" + key, "native")).reshape(320, 56, 128)
        if key != "v":
            h = native_norm(h, w("attn.norm_" + key).float().numpy(), 1.0e-5, 320)
            h = rotate(h, pos, 16, 10000.0, True)
        heads[key] = h
    ctx = []
    for i in range(56):
        q, k, v = [heads[key][:, i] for key in "qkv"]
        probabilities = rne(native_softmax(matrix(dot, q, k.T) * np.float32(128**-0.5), 320))
        ctx.append(rne(matrix(dot, probabilities, v)))
    o = save("attention", linear(np.concatenate(ctx, axis=1), "attn.to_out.0", "native"))
    r = save("res1", residual(x, o, "msa"))
    f = save("mlp", norm(r, "mlp", "norm2"))
    up, gate = np.split(rne(linear(f, "ff.net.0.proj", "native")), 2, axis=1)
    silu = rne(gate * native_reciprocal(np.float32(1) + native_exp(-gate)) + np.float32(0))
    y = save("ffn", rne(linear(rne(up * silu), "ff.net.2", "native", 3840)))
    save("res2", residual(r, y, "mlp"))

    for kind in ("bf16", "w8", "w8_contiguous"):

        def rms(t, name):
            return F.rms_norm(t, (t.shape[-1],), w(name), eps=1.0e-5)

        hidden = torch.from_numpy(x).bfloat16()
        a = rms(hidden, "norm1") * cond["scale_msa"] + cond["shift_msa"]
        save("msa", a, kind)
        qkv = []
        for key in "qkv":
            h = linear(a, "attn.to_" + key, kind).reshape(320, 56, 128)
            if key != "v":
                h = rms(h, "attn.norm_" + key)
                h = torch.from_numpy(rotate(h.float().numpy(), pos, 16, 10000.0, True)).bfloat16()
            qkv.append(h.transpose(0, 1)[None])
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            attn = F.scaled_dot_product_attention(*qkv)
        o = linear(attn[0].transpose(0, 1).flatten(1), "attn.to_out.0", kind)
        save("attention", o, kind)
        r = hidden + cond["gate_msa"] * o
        save("res1", r, kind)
        f = rms(r, "norm2") * cond["scale_mlp"] + cond["shift_mlp"]
        save("mlp", f, kind)
        up, gate = linear(f, "ff.net.0.proj", kind).chunk(2, dim=-1)
        y = linear(up * F.silu(gate), "ff.net.2", kind)
        save("ffn", y, kind)
        save("res2", r + cond["gate_mlp"] * y, kind)

    report["comparisons"] = {}
    for name in report["outputs"]["native"]:
        vals = {}
        for mode in ("native", "w8", "bf16", "w8_contiguous"):
            path = args.out / (mode + "-" + name + ".bin")
            # Compare the same BF16 block boundary after the O projection.
            vals[mode] = (
                rne(np.fromfile(path, "<f4"))
                if name == "attention" and mode == "native"
                else widen(np.fromfile(path, "<u2"))
            )
        report["comparisons"][name] = {
            k + "_vs_" + b: score(vals[k], vals[b])
            for k, b in (
                ("native", "w8"),
                ("native", "bf16"),
                ("w8", "bf16"),
                ("native", "w8_contiguous"),
                ("w8_contiguous", "bf16"),
                ("w8", "w8_contiguous"),
            )
        }
    (args.out / "reference.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("fixture", "out", "weights", "library"):
        cli.add_argument("--" + field, type=Path, required=True)
    with torch.no_grad():
        run(cli.parse_args())
