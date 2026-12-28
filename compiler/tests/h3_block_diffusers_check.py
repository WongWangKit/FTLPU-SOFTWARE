"""Check the contiguous W8 and BF16 CPU reference paths against the unmodified Diffusers block.

No device outputs are read. This independent check loads only the layer-zero
weights and timestep embedder. It never constructs the full transformer.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import diffusers
from diffusers.models.transformers import transformer_minimax_h3 as h3
from diffusers.models.embeddings import Timesteps, TimestepEmbedding

from block_weight_quantization import dequantized_nk, quantize
from h3_block_inputs import CONFIG, DIFFUSERS, SHARD, SHAPE, digest, open_shard, require, verify_shard
from h3_block_link import STAGES, load


def raw(x):
    return x.detach().contiguous().view(torch.uint8).numpy().tobytes()


def independent_w8(layer):
    """Change weights in memory only. Keep the same Diffusers forward path."""
    totals = dict(codes=0, scales=0)
    for name, module in layer.named_modules():
        if not isinstance(module, torch.nn.Linear) or name.startswith("adaln_proj."):
            continue
        w = module.weight
        require(module.bias is None and w.dtype == torch.bfloat16, name)
        parts = w.chunk(2) if name == "ff.net.0.proj" else (w,)
        for half in parts:
            for stripe in half.split(320, dim=0):
                codes, scales = quantize(stripe.float().numpy(), 320)
                stripe.copy_(dequantized_nk(codes, scales, 320))
                totals["codes"] += codes.size
                totals["scales"] += scales.size
    require(totals == dict(codes=385351680, scales=3859), "unexpected H3 W8 projection set")
    return totals


@torch.no_grad()
def run(args):
    torch.set_num_threads(3)
    cfg = load(args.weights / "config.json")
    require(digest(args.weights / "config.json") == CONFIG, "wrong transformer profile")
    manifest = load(args.fixture / "manifest.json")
    references = load(args.reference / "reference.json")
    require(verify_shard(args.weights / SHARD) == manifest["checkpoint"], "weights changed")
    require(
        references["revision"] == manifest["revision"] and manifest["diffusers"] == DIFFUSERS,
        "revision mismatch",
    )
    root = Path(h3.__file__).parent.parent
    sources = {
        key: digest(root / key)
        for key in (
            "transformers/transformer_minimax_h3.py",
            "embeddings.py",
            "attention.py",
            "activations.py",
            "attention_dispatch.py",
        )
    }
    require(
        sources["transformers/transformer_minimax_h3.py"]
        == "435873d9bc26b8770342961e18cb20324aeeaa4d045e85e0941638d4857d7db3",
        f"install Diffusers at {DIFFUSERS}",
    )
    with torch.device("meta"):
        block = h3.MiniMaxH3TransformerBlock(
            **{
                k: cfg[k]
                for k in "hidden_size num_attention_heads attention_head_dim ffn_dim time_embed_dim norm_eps qk_norm_eps".split()
            }
        )
        embed = TimestepEmbedding(
            in_channels=cfg["freq_dim"],
            time_embed_dim=cfg["time_embed_hidden_dim"],
            out_dim=cfg["time_embed_dim"],
        )
    with open_shard(str(args.weights / SHARD), framework="pt") as src:
        for module, prefix in ((block, "transformer_blocks.0."), (embed, "time_embedder.")):
            module.load_state_dict(
                {k: src.get_tensor(prefix + k) for k in module.state_dict()}, strict=True, assign=True
            )
            module.eval()

    def read(name, dtype):
        file = args.fixture / name
        require(digest(file) == manifest["files"][name]["sha256"], name)
        return torch.frombuffer(bytearray(file.read_bytes()), dtype=dtype).reshape(
            manifest["files"][name]["shape"]
        )

    times = read("timestep.f32", torch.float32)
    idx = read("tags.i64", torch.long)
    require(
        times.tolist() == [0.0] and idx.tolist() == [1] * 32 + [2] * 32 + [0] * 256, "wrong condition IDs"
    )
    data = read("hidden.bf16", torch.bfloat16)[None]
    temb = embed(Timesteps(cfg["freq_dim"], flip_sin_to_cos=True, downscale_freq_shift=0)(times))
    require(raw(temb) == raw(read("temb.f32", torch.float32)), "official embedding")
    expected = torch.stack(block.adaln_proj(temb), dim=1)
    require(raw(expected) == raw(read("adaln.bf16", torch.bfloat16)), "official AdaLN")
    rotary = h3.MiniMaxH3RotaryPosEmbed(cfg["rope_freq_dim"], cfg["rope_theta"])(
        read("positions.f32", torch.float32)
    )
    values = {}

    def record(name, x):
        require(
            name not in values and tuple(x.shape) == (1, *SHAPE) and x.dtype == torch.bfloat16,
            "invalid " + name,
        )
        values[name] = raw(x)

    block.attn.register_forward_pre_hook(lambda _, a: record("msa", a[0]))
    block.attn.register_forward_hook(lambda _, a, y: record("attention", y))
    block.norm2.register_forward_pre_hook(lambda _, a: record("res1", a[0]))
    block.ff.register_forward_pre_hook(lambda _, a: record("mlp", a[0]))
    block.ff.register_forward_hook(lambda _, a, y: record("ffn", y))
    summary = dict(
        revision=manifest["revision"],
        diffusers=DIFFUSERS,
        version=diffusers.__version__,
        torch=torch.__version__,
        sources=sources,
        timestep=digest(args.fixture / "temb.f32"),
        adaln=digest(args.fixture / "adaln.bf16"),
        cpu="torch CPU SDPA math",
        comparisons={},
    )
    for mode in ("bf16", "w8_contiguous"):
        values.clear()
        if mode == "w8_contiguous":
            summary["quantized"] = independent_w8(block)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            record("res2", block(data, temb, idx, rotary))
        require(list(values) == STAGES, "block call order")
        comparisons = {}
        for name, bits in values.items():
            ref = (args.reference / f"{mode}-{name}.bin").read_bytes()
            require(
                len(bits) == len(ref)
                and hashlib.sha256(ref).hexdigest() == references["outputs"][mode][name],
                f"{name} reference identity",
            )
            observed = hashlib.sha256(bits).hexdigest()
            diff = int(
                (
                    torch.frombuffer(bytearray(bits), dtype=torch.int16)
                    != torch.frombuffer(bytearray(ref), dtype=torch.int16)
                ).sum()
            )
            comparisons[name] = dict(sha256=observed, element_differences=diff)
        summary["comparisons"][mode] = comparisons
        print(mode, {name: item["element_differences"] for name, item in comparisons.items()}, flush=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    require(
        not any(m["element_differences"] for d in summary["comparisons"].values() for m in d.values()),
        "PyTorch reference differs from Diffusers block",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("fixture", "reference", "weights", "out"):
        cli.add_argument("--" + field, type=Path, required=True)
    run(cli.parse_args())
