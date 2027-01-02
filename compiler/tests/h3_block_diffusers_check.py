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


def isolate(block, data, temb, idx, rotary, values, table, refs, args):
    """Diagnostic only. Feed native *CPU* edges to the W8 Diffusers stages.

    The hooks registered by run() see each value before substitution. Only
    the four projection inputs and outputs are replaced. Both residuals must
    follow from the original BF16 residual addition and gate multiplication.
    """
    from h3_block_reference import score

    def earlier(name):
        path = args.reference / f"native-{name}.bin"
        require(digest(path) == refs["outputs"]["native"][name], name)
        dtype = torch.float32 if name == "attention" else torch.bfloat16
        return torch.frombuffer(bytearray(path.read_bytes()), dtype=dtype).reshape(1, *SHAPE)

    inputs = {name: earlier(name) for name in STAGES}
    native = {name: x.bfloat16() for name, x in inputs.items()}
    values.clear()
    handles = []
    for module, source, result in ((block.attn, "msa", "attention"), (block.ff, "mlp", "ffn")):
        handles.append(module.register_forward_pre_hook(lambda _, a, s=source: (native[s], *a[1:])))
        handles.append(module.register_forward_hook(lambda _, a, y, k=result: native[k]))
    try:
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            values["res2"] = raw(block(data, temb, idx, rotary))
    finally:
        for handle in handles:
            handle.remove()
    require(list(values) == STAGES, "incomplete isolated check")
    measured = {}
    for name, b in values.items():
        comparator = torch.frombuffer(bytearray(b), dtype=torch.bfloat16).reshape(1, *SHAPE)
        measured[name] = score(native[name].float().numpy(), comparator.float().numpy())
    for name in ("res1", "res2"):
        require(measured[name]["exact_mismatches"] == 0, f"wrong {name} at fixed inputs")
    guards = {}
    for name, base, update, gate_id in (
        ("res1", data, inputs["attention"], 2),
        ("res2", native["res1"], inputs["ffn"], 5),
    ):
        gate = table[:, gate_id].index_select(0, idx).float()
        target = native[name].view(torch.int16)
        product = gate * update.bfloat16().float()
        late = (base.float() + product).bfloat16()
        guards[name + "_skip_product_round"] = int((late.view(torch.int16) != target).sum())
        if name == "res1":
            wrong = base + (gate * update).bfloat16()
            guards["res1_skip_O_round"] = int((wrong.view(torch.int16) != target).sum())
    require(all(guards.values()), "rounding changes would not be detectable")
    report = dict(
        feed="native CPU inputs to each W8 projection, original Diffusers residuals",
        local_native_vs_torch_w8=measured,
        changed_elements_if_rounding_removed=guards,
    )
    args.isolated.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print("Fixed-input residual checks", guards, flush=True)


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
    if args.isolated:
        isolate(block, data, temb, idx, rotary, values, expected, references, args)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("fixture", "reference", "weights", "out"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument(
        "--isolated", type=Path, help="separate CPU check with fixed native projection inputs and outputs"
    )
    run(cli.parse_args())
