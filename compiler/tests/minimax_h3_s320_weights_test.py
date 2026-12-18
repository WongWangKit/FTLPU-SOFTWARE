"""Verify S320 H3 model constants before invoking the current compiler."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from wan_weight_quantization import quantize


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for data in iter(lambda: src.read(4 << 20), b""):
            h.update(data)
    return h.hexdigest()


def tensor(path, key, dtype, shape):
    with path.open("rb") as src:
        n = int.from_bytes(src.read(8), "little")
        desc = json.loads(src.read(n))[key]
    start, stop = desc["data_offsets"]
    kind = {"BF16": "<u2", "F32": "<f4"}[dtype]
    if (desc["dtype"] != dtype or desc["shape"] != list(shape)
            or stop-start != np.prod(shape)*np.dtype(kind).itemsize):
        raise ValueError(f"invalid checkpoint tensor {key}")
    return np.memmap(path, dtype=kind, mode="r", offset=8+n+start, shape=tuple(shape))


def graph(folder):
    g = json.loads((folder/"graph.json").read_bytes())
    constants = {Path(v["file"]).name: Path(v["file"]) for v in g["constants"]}
    if len(constants) != len(g["constants"]):
        raise ValueError("duplicate input file name")
    return {n["name"]: n["kernel"] for n in g["nodes"]}, constants


def check_matrix(path, key, dtype, node, binding):
    m, k, n = (int(re.search(fr"{c}=(\d+):i64", node)[1]) for c in "mkn")
    if m != 320 or binding.stat().st_size != k*n:
        raise ValueError("incorrect S320 weight binding")
    source = tensor(path, key, dtype, [n, k])
    codes = np.memmap(binding, mode="r", dtype="i1", shape=(k, n))
    scales = np.fromstring(re.search(r"rhs_block_scales=array<f32:\s*([^>]+)>", node)[1],
                           sep=",", dtype="<f4")
    expected = []
    for start in range(0, n, 320):
        rows = source[start:start+320]
        if dtype == "BF16":
            rows = (rows.astype("<u4") << 16).view("<f4")
        current, scale = quantize(rows, 320)
        np.testing.assert_array_equal(current, codes[:, start:start+len(rows)])
        expected.extend(scale.ravel())
    np.testing.assert_array_equal(scales, expected)
    return dict(tensor=key, shape_nk=[n, k], codes=k*n, scales=len(scales),
                codes_sha256=sha(binding), scales_sha256=hashlib.sha256(scales.tobytes()).hexdigest())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "visual", "ffn", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--dit", type=Path)
    a = cli.parse_args()
    report = dict(status="failed", revision="12253298adb81e36757eabebb81d2ba1c0cc70cc",
                  scope="input audit only; no device execution", command=sys.argv, matrices={})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        old = a.results/"public_lowering/attention_ffn"
        att, files = graph(old/"attention_s320")
        att0, files0 = graph(a.results/"hidden_to_o_s320")
        if att != att0 or files.keys() != files0.keys() or len(files) != 8:
            raise ValueError("attention graph or inputs changed")
        for name, path in files.items():
            if sha(path) != sha(files0[name]):
                raise ValueError("attention boundary mismatch: "+name)
        report["attention_inputs"] = {k: sha(p) for k, p in files.items()}
        report["attention_source"] = "two matching W8 fixtures only"
        if a.dit:
            if sha(a.dit) != "2d847200c45c09dd7f973c1b096663068408ef851ee0b3711d059b6dc5dcd028":
                raise ValueError("expected pinned DiT shard 1")
            for tag in ("q", "k", "v", "out"):
                name = "to_"+tag
                key = "transformer_blocks.0.attn."+name+(".0" if tag == "out" else "")+".weight"
                report["matrices"][name] = check_matrix(a.dit, key, "BF16", att[name], files[tag+"_weight.i8"])
            for tag in "qk":
                gamma = tensor(a.dit, "transformer_blocks.0.attn.norm_"+tag+".weight", "BF16", [128])
                np.testing.assert_array_equal(gamma.astype("<u4") << 16, np.fromfile(files[tag+"_gamma.f32"], "<u4"))
            report["attention_source"] = "pinned official DiT shard 1"
        ffn, inputs = graph(old/"ffn_s320")
        if sha(a.ffn) != "f4fee6e55c9168e95d2d3c55f42b9b763af22b0f9dbed93b2cac172afb067b85":
            raise ValueError("expected original H3 BF16 block-0 FFN subset")
        for name, suffix in [("ffn.w1", "0.proj"), ("ffn.w2", "2")]:
            key = "transformer_blocks.0.ff.net."+suffix+".weight"
            report["matrices"][name] = check_matrix(a.ffn, key, "BF16", ffn[name], inputs[name+".weight.i8"])
        visual, inputs = graph(a.results/"video_vae/block0_7x16x16/segmented/qkv_rows_0_320")
        if sha(a.visual) != "72f4c6be84ac0674f27398cde991dd9d719762f3952c4921aa66b2ce542f6374":
            raise ValueError("expected official Visual VAE shard 1")
        prefix = "decoder.transformer_blocks.0."
        norm = tensor(a.visual, prefix+"norm1.weight", "F32", [2048])
        np.testing.assert_array_equal(norm, np.fromfile(inputs["visual.norm1.weight.f32"], "<f4"))
        import torch
        for tag in "qkv":
            name = "visual.attn.to_"+tag
            key = prefix+"attn.to_"+tag
            report["matrices"][name] = check_matrix(a.visual, key+".weight", "F32", visual[name],
                                                     inputs[name+".weight.i8"])
            bias = tensor(a.visual, key+".bias", "F32", [2048])
            bits = torch.tensor(bias).bfloat16().float().numpy().view("<u4") >> 16
            np.testing.assert_array_equal(bits, np.fromfile(inputs[name+".bias.bf16"], "<u2"))
        report.update(status="verified", visual_bias_and_norm=True)
    except Exception as exc:
        report["error"] = str(exc)[:500]
        raise
    finally:
        a.out.write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
