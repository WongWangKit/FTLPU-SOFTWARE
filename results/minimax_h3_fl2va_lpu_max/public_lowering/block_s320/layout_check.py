"""Verify the synthetic block boundary using the pinned public packing and scheduling helpers.

No prompts, VAE, diffusion steps or transformer layers run in this check.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from diffusers.modular_pipelines.minimax_h3 import before_denoise as packing
from diffusers.models.transformers import transformer_minimax_h3 as h3
from diffusers.schedulers import scheduling_minimax_h3 as scheduling


def require(ok, why):
    if not ok:
        raise ValueError(why)


def check(args):
    manifest = json.loads((args.fixture / "manifest.json").read_bytes())
    sources = {}
    for module, expected in (
        (packing, "530b007c1d689c3ee1fc1690527f5253522d2da6b44dd326bec99faaf9f72fff"),
        (scheduling, "307d5bf755337ef00c47237f9ac8be116e627d26e1df3b5f0bd504a80f9de8dd"),
        (h3, "435873d9bc26b8770342961e18cb20324aeeaa4d045e85e0941638d4857d7db3"),
    ):
        path = Path(module.__file__)
        sources[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        require(sources[path.name] == expected, str(path))
    config = (args.weights / "config.json").read_bytes()
    require(hashlib.sha256(config).hexdigest() == manifest["config"], "wrong config")
    model = json.loads(config)
    patch = tuple(model["patch_size"])
    positions, tags, video, audio, text, nv, na = packing.MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        text_token_tags=torch.ones(32, dtype=torch.long),
        num_latent_frames=4,
        latent_height=16,
        latent_width=16,
        num_audio_latents=16,
        patch_size=patch,
        audio_channels=2,
        audio_tag=2,
        video_tag=0,
        keyframe_anchors=(),
    )
    for index, (a, b) in zip((text, audio, video), [(0, 32), (32, 64), (64, 320)], strict=True):
        require(torch.equal(index, torch.arange(a, b)), "packed order")
    require(nv == na == 0 and patch == (1, 2, 2), "unexpected condition")

    # Two endpoints describe a single call at sigma=1. No scheduler step() is made.
    def at_start(shift):
        scheduler = scheduling.MiniMaxH3Scheduler(shift=shift)
        scheduler.set_timesteps(num_inference_steps=2, device="cpu")
        require(scheduler.sigmas.tolist() == [1.0, 0.0], "sigma endpoints")
        return scheduler.timesteps.item()

    times, rows = packing.MiniMaxH3SetTimestepsStep.build_row_timesteps(
        video, audio, nv, na, 32, at_start(12), at_start(3), 0.0, 0.0
    )
    require(times.tolist() == [0.0] and rows.count_nonzero().item() == 0, "timestep")
    indices = rows * h3.MINIMAX_H3_MODALITY_NUM + tags
    checked = {}
    for name, value in [
        ("positions.f32", positions.float()),
        ("tags.i64", tags),
        ("timestep.f32", times),
        ("adaln_indices.i64", indices),
    ]:
        raw = (args.fixture / name).read_bytes()
        require(raw == value.contiguous().view(torch.uint8).numpy().tobytes(), name)
        checked[name] = hashlib.sha256(raw).hexdigest()
        require(checked[name] == manifest["files"][name]["sha256"], "wrong manifest")
    rope = h3.MiniMaxH3RotaryPosEmbed(model["rope_freq_dim"], model["rope_theta"])
    require(
        all(torch.equal(a, b) for a, b in zip(rope(positions), rope(positions.float()), strict=True)),
        "rotary",
    )
    return dict(
        sources=sources,
        revision=manifest["revision"],
        diffusers=manifest["diffusers"],
        patch=patch,
        latent=[4, 16, 16],
        audio=[2, 16],
        order=["text", "audio", "video"],
        rows=[32, 32, 256],
        condition_rows=nv + na,
        shifts=dict(video=12, audio=3),
        sigma=1,
        timestep=times.tolist(),
        inputs=checked,
        rotary_fp32_exact=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "fixture", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    a = p.parse_args()
    record = check(a)
    a.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    print("Verified 320 row assignments, 960 coordinates, timestep and AdaLN indices.")
