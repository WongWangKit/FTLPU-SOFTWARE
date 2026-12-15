"""Official MiniMax H3 visual decoder boundaries on LPU-MAX. No transformer blocks."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from minimax_h3_attention_input_test import file_hash, record_h3_utilization
from wan_pre_ffn_test import (
    Graph,
    ROOT,
    SafeTensorFile,
    bf16_bits,
    compare,
    execute_graph,
    hardware_linear,
    normalized,
    projection_k_page_width,
    quantize,
)


def i64s(items):
    return "array<i64: " + ", ".join(map(str, items)) + ">"


def run(args):
    grid = tuple(args.grid)
    tokens = math.prod(grid)
    out = (
        args.out
        or ROOT
        / "results/minimax_h3_fl2va_lpu_max/video_vae"
        / (args.boundary + "_" + "x".join(map(str, grid)))
    ).resolve()
    out.mkdir(parents=True, exist_ok=True)
    config_path = args.weights / "config.json"
    prov = json.loads((args.weights / "provenance.json").read_text())
    cfg = json.loads(config_path.read_text())
    path = args.weights / "model.safetensors"
    if (
        prov["repo"] != "MiniMaxAI/MiniMax-H3"
        or cfg["_class_name"] != "AutoencoderKLMiniMaxH3"
        or file_hash(path) != prov["subset_sha256"]
        or file_hash(config_path) != prov["config_sha256"]
    ):
        raise ValueError("H3 VAE official weight or config provenance mismatch")
    store = SafeTensorFile(path)
    target = json.loads(args.target.read_text(encoding="utf-8-sig"))
    tile = target["topology"]["tiles_per_slice"] * target["topology"]["lanes_per_tile"]
    if tile != 320:
        raise ValueError("this acceptance profile uses 320x320 W8 scale blocks on MAX")
    channels = cfg["latent_channels"]
    width = cfg["decoder_attention_head_dim"] * cfg["decoder_num_attention_heads"]
    rgb = cfg["out_channels"]
    registers = cfg["decoder_num_register_tokens"]
    spatial = math.prod(cfg["spatial_downsample_factors"])
    patch = (math.prod(cfg["temporal_downsample_factors"]), spatial, spatial)
    t, h, w = grid
    pt, ph, pw = patch
    shape = (rgb, t * pt, h * ph, w * pw)
    rng = np.random.default_rng(args.seed)
    g = Graph(out)
    params = {}

    def random_bf16(dims):
        return torch.from_numpy(rng.standard_normal(dims, dtype=np.float32)).bfloat16().float()

    def linear(name, x):
        weight = store.read(name + ".weight")
        bias = store.read(name + ".bias")
        if weight.ndim != 2 and not (weight.ndim == 5 and weight.shape[2:] == (1, 1, 1)):
            raise ValueError(f"{name} requires a linear or pointwise Conv3d weight, got {weight.shape}")
        weight = weight.reshape(weight.shape[:2])
        codes, scales = quantize(weight, tile)
        params[name] = (codes, scales, bias)
        return g.linear(name, x, params[name])

    def reference_linear(name, x, hw):
        if hw:
            page = projection_k_page_width(plan, name)
            return hardware_linear(
                x, params[name], tile, page or math.ceil(x.shape[-1] / tile) * tile, page_width=page
            )
        weight = store.read(name + ".weight")
        return F.linear(
            x,
            torch.from_numpy(weight.reshape(weight.shape[:2])),
            torch.from_numpy(store.read(name + ".bias")),
        )

    if args.boundary == "input":
        latent = random_bf16((channels, *grid))
        raw = g.constant("decoder_latent", bf16_bits(latent.numpy()), "bf16")
        x = g.op(
            "pack_latent",
            "video_patches",
            [raw],
            f"grid={i64s(grid)},patch={i64s([1,1,1])},unpack=false",
            [tokens, channels],
            "bf16",
        )
        x = linear("post_quant_conv", x)
        x = linear("decoder.proj_in", x)
        regs = torch.from_numpy(store.read("decoder.register_tokens")).reshape(registers, width)
        # Build the constant suffix from learned registers followed by a zero CLS row.
        # update_rows leaves these constants in place and supplies every video row on chip.
        base = np.zeros((tokens + registers + 1, width), dtype=np.float32)
        base[tokens:-1] = regs.numpy()
        suffix = g.constant("sequence_template", bf16_bits(base), "bf16")
        result = g.op("decoder.sequence", "update_rows", [suffix, x], "offset=0:i64", base.shape, "bf16")

        def reference(hw):
            rows = latent.permute(1, 2, 3, 0).reshape(tokens, channels)
            rows = reference_linear("decoder.proj_in", reference_linear("post_quant_conv", rows, hw), hw)
            suffix_rows = regs.bfloat16().float() if hw else regs
            return torch.cat([rows, suffix_rows, torch.zeros(1, width)])

    else:
        hidden = random_bf16((tokens + registers + 1, width))
        x = g.constant("last_hidden", bf16_bits(hidden.numpy()), "bf16")
        gain, bias = (store.read("decoder.norm_out." + key) for key in ("weight", "bias"))
        eps = cfg["decoder_norm_eps"]
        # Normalization and projection are token-local. Discard auxiliary tokens at the boundary.
        x = g.op("video_rows", "slice_rows", [x], "offset=0:i64", [tokens, width], "bf16")
        norm = g.op(
            "decoder.norm_out",
            "layer_norm",
            [x, g.constant("gain", gain, "f32"), g.constant("shift", bias, "f32")],
            f"epsilon={eps:.9e}:f32",
            [tokens, width],
            "bf16",
        )
        x = linear("decoder.proj_out", norm)
        result = g.op(
            "decoder_video",
            "video_patches",
            [x],
            f"grid={i64s(grid)},patch={i64s(patch)},unpack=true,ftlpu.channel_first_patch",
            shape,
            "bf16",
        )

        def reference(hw):
            x = hidden[:tokens]
            x = (
                torch.from_numpy(normalized(x.numpy(), gain, eps, tile, bias))
                if hw
                else F.layer_norm(x, (width,), torch.from_numpy(gain), torch.from_numpy(bias), eps)
            )
            patch_rows = reference_linear("decoder.proj_out", x, hw)
            return torch.einsum(
                "thwcijk->ctihjwk", patch_rows.reshape(t, h, w, rgb, pt, ph, pw)
            ).reshape(shape)

    g.save([result])
    summary = dict(
        status="running",
        boundary=args.boundary,
        model=prov["repo"],
        revision=prov["revision"],
        weight_sha256=prov["subset_sha256"],
        target_sha256=file_hash(args.target),
        seed=args.seed,
        grid=grid,
        patch=patch,
        input_shape=raw["shape"] if args.boundary == "input" else list(hidden.shape),
        output_shape=result["shape"],
        persistent_state=[],
        weight_scale_block=tile,
        input_dtype="bf16",
        output_dtype="bf16",
        accumulation_dtype="f32",
        weight_dtype="symmetric int8 per tile",
        batch_size=1,
        atol=2e-5,
        rtol=0.008,
        limit_relative_l2=0.001,
    )

    def save():
        tmp = out / "summary.tmp"
        tmp.write_text(json.dumps(summary, indent=2))
        tmp.replace(out / "summary.json")

    save()
    try:
        if args.compile_only:
            execute_graph(args.build, args.target, out, "H3 visual decoder " + args.boundary,
                          progress=True, compile_only=True)
            summary.update(status="compiled", phase="raw-macro issues verified")
            return
        runtime = execute_graph(
            args.build, args.target, out, "H3 visual decoder " + args.boundary, progress=True
        )
        summary["runtime"] = runtime
        summary["compute_utilization"] = record_h3_utilization(out, target, runtime, g.nodes)
        plan = json.loads((out / "graph_plan.json").read_bytes())
        actual = (np.fromfile(out / "actual.0.bin", "<u2").astype("<u4") << 16).view("<f4")
        if actual.size != math.prod(result["shape"]) or not np.isfinite(actual).all():
            raise ValueError("invalid device output size or non-finite values")
        for mode in ("hardware_order_w8", "checkpoint_fp32"):
            ref = reference(mode == "hardware_order_w8").reshape(-1).numpy()
            summary[mode] = compare(actual, ref, summary["rtol"], summary["atol"])
            if mode == "hardware_order_w8":
                if args.boundary == "input":
                    sections = {
                        "video_tokens": (0, tokens * width),
                        "register_tokens": (tokens * width, (tokens + registers) * width),
                        "cls_token": ((tokens + registers) * width, actual.size),
                    }
                else:
                    pixels = math.prod(shape[1:])
                    sections = {f"channel_{c}": (c * pixels, (c + 1) * pixels) for c in range(rgb)}
                summary["max_abs_by_section"] = {
                    name: float(np.abs(actual[lo:hi] - ref[lo:hi]).max())
                    for name, (lo, hi) in sections.items()
                    if hi > lo
                }
        check = summary["hardware_order_w8"]
        if check["outside_tolerance"] or check["relative_l2"] > summary["limit_relative_l2"]:
            raise ValueError("hardware-order W8 output exceeded acceptance threshold")
        summary["status"] = "passed"
    except Exception as error:
        summary.update(status="failed", error=str(error))
        raise
    finally:
        save()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("boundary", choices=["input", "output"])
    cli.add_argument("--grid", nargs=3, type=int, default=[2, 1, 3], metavar=("T", "H", "W"))
    cli.add_argument("--seed", type=int, default=20261130)
    cli.add_argument(
        "--weights", type=Path, default=ROOT.parent / "outputs/minimax_h3_fl2va/video_vae_boundaries"
    )
    cli.add_argument("--target", type=Path, default=ROOT.parent / "FTLPU-CMODEL/config/ftlpu-max.json")
    cli.add_argument("--build", type=Path, default=ROOT / "build-max")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--compile-only", action="store_true", help="Compile and verify raw-macro issue streams.")
    args = cli.parse_args()
    if min(args.grid) <= 0:
        cli.error("grid extents must be positive")
    torch.set_num_threads(2)
    with torch.inference_mode():
        run(args)
