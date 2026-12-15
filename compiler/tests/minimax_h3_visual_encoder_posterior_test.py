"""H3 Visual VAE encoder quant_conv, from encoder features to raw posterior moments."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from minimax_h3_attention_input_test import file_hash, record_h3_utilization
from minimax_h3_video_vae_test import i64s
from wan_pre_ffn_test import (
    Graph, ROOT, SafeTensorFile, bf16_bits, compare, execute_graph, hardware_linear, quantize,
)

REVISION = "12253298adb81e36757eabebb81d2ba1c0cc70cc"


def run(args):
    prov = json.loads((args.weights / "provenance.json").read_text())
    config_path = args.weights / "config.json"
    checkpoint = args.weights / "model.safetensors"
    cfg = json.loads(config_path.read_text())
    if (prov["repo"] != "MiniMaxAI/MiniMax-H3" or prov["revision"] != REVISION
            or cfg["_class_name"] != "AutoencoderKLMiniMaxH3"
            or file_hash(config_path) != prov["config_sha256"]
            or file_hash(checkpoint) != prov["subset_sha256"]):
        raise ValueError("H3 checkpoint provenance mismatch")
    store = SafeTensorFile(checkpoint)
    weight = store.read("quant_conv.weight")
    bias = store.read("quant_conv.bias")
    latent = cfg["latent_channels"]
    channels = 2 * latent
    if weight.shape != (channels, channels, 1, 1, 1) or bias.shape != (channels,):
        raise ValueError("expected a pointwise joint projection for mean and log variance")
    target = json.loads(args.target.read_text(encoding="utf-8-sig"))
    tile = target["topology"]["tiles_per_slice"] * target["topology"]["lanes_per_tile"]
    if tile != 320:
        raise ValueError("the H3 MAX reference uses 320x320 weight scale blocks")
    grid = args.grid
    rows = math.prod(grid)
    shape = (channels, *grid)
    out = (args.out or ROOT / "results/minimax_h3_fl2va_lpu_max/visual_encoder_posterior"
           / "x".join(map(str, grid))).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    features = torch.from_numpy(rng.standard_normal(shape, dtype=np.float32)).bfloat16().float()
    params = (*quantize(weight[:, :, 0, 0, 0], tile), bias)
    g = Graph(out)
    raw = g.constant("encoder_features", bf16_bits(features.numpy()), "bf16")
    attrs = f"grid={i64s(grid)},patch={i64s([1, 1, 1])}"
    flat = g.op("pack_features", "video_patches", [raw], attrs + ",unpack=false", [rows, channels], "bf16")
    projected = g.linear("quant_conv", flat, params)
    moments = g.op("unpack_moments", "video_patches", [projected], attrs + ",unpack=true", shape, "bf16")
    g.save([moments])
    summary = dict(status="running", scope="Visual VAE encoder quant_conv raw moments",
                   model=prov["repo"], revision=REVISION, weight_sha256=prov["subset_sha256"],
                   grid=grid, input_shape=shape, output_shape=shape, batch_size=1, persistent_state=[],
                   target_sha256=file_hash(args.target), seed=args.seed, weight_scale_block=tile,
                   input_dtype="bf16", output_dtype="bf16", accumulation_dtype="f32",
                   weight_dtype="symmetric int8 per tile", atol=2e-5, rtol=0.008, limit_relative_l2=0.001)
    def save():
        tmp = out / "summary.tmp"
        tmp.write_text(json.dumps(summary, indent=2))
        tmp.replace(out / "summary.json")
    save()
    try:
        runtime = execute_graph(args.build, args.target, out, "H3 Visual VAE encoder quant_conv",
                                progress=True, compile_only=args.compile_only)
        if args.compile_only:
            summary.update(status="compiled", phase="raw-macro issues verified")
            return
        summary["runtime"] = runtime
        summary["compute_utilization"] = record_h3_utilization(out, target, runtime, g.nodes)
        bits = np.fromfile(out / "actual.0.bin", "<u2")
        actual = (bits.astype("<u4") << 16).view("<f4").reshape(shape)
        if not np.isfinite(actual).all() or runtime["host_operations"] != 0:
            raise ValueError("invalid device output or model-level host operation")
        x = features.movedim(0, -1).reshape(rows, channels)
        hw = hardware_linear(x, params, tile, tile)
        hw = hw.reshape(*grid, channels).movedim(-1, 0)
        fp32 = F.conv3d(features.unsqueeze(0), torch.from_numpy(weight), torch.from_numpy(bias))[0]
        for label, reference in (("hardware_order_w8", hw), ("checkpoint_fp32", fp32)):
            report = {}
            for name, subset in (("all", slice(None)), ("mean", slice(None, latent)), ("raw_logvar", slice(latent, None))):
                measured = actual[subset].reshape(-1)
                expected = reference[subset].contiguous().view(-1).numpy()
                report[name] = compare(measured, expected, summary["rtol"], summary["atol"])
            summary[label] = report
        if any(check["outside_tolerance"] or check["relative_l2"] > summary["limit_relative_l2"]
               for check in summary["hardware_order_w8"].values()):
            raise ValueError("posterior parameters exceeded hardware-order W8 tolerances")
        summary["status"] = "passed"
    except Exception as exc:
        summary.update(status="failed", error=str(exc))
        raise
    finally:
        save()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path, default=ROOT.parent / "outputs/minimax_h3_fl2va/visual_encoder_posterior")
    cli.add_argument("--build", type=Path, default=ROOT / "build-max")
    cli.add_argument("--target", type=Path, default=ROOT.parent / "FTLPU-CMODEL/config/ftlpu-max.json")
    cli.add_argument("--grid", type=int, nargs=3, default=[4, 16, 16], metavar=("T", "H", "W"))
    cli.add_argument("--out", type=Path)
    cli.add_argument("--seed", type=int, default=20261130)
    cli.add_argument("--compile-only", action="store_true")
    args = cli.parse_args()
    if min(args.grid) < 1:
        cli.error("grid extents must be positive")
    torch.set_num_threads(2)
    with torch.inference_mode():
        run(args)
