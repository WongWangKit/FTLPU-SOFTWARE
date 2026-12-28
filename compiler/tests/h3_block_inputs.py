"""Prepare the official single-step H3 layer-zero condition cache and S320 inputs.

Only externally supplied tensors and reusable per-step constants are written.
Nothing here consumes an intermediate activation of the device execution.
"""

import argparse
from functools import partial
import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch.nn import functional as F

from frontend_h3_attention_test import INPUTS, WEIGHTS, digest
from minimax_h3_joint_attention_test import packed_grid

REVISION = "12253298adb81e36757eabebb81d2ba1c0cc70cc"
DIFFUSERS = "f53d552036a0d1bd5570782a39cd40cfabf112bc"
CONFIG = "74c11bff524336576096993cbfcdcdc2ef4fa2fa4409df693bdcbc6c666282ae"
SHARD = "diffusion_pytorch_model-00001-of-00014.safetensors"
# Sorted content digests pin the entire embedder and block, including
# the AdaLN, RMSNorm and FFN tensors, even with a sparse shard cache.
PARAMETERS = "5542a1ab4b54e77d3039b567802464507a968755d8d59593324dd49da2f645b9"
SHAPE = 320, 5376
NAMES = "shift_msa scale_msa gate_msa shift_mlp scale_mlp gate_mlp".split()


# Avoid mapping the 4.8 GB sparse checkpoint into one torch.UntypedStorage.
# Read just the authenticated tensors used in this block (safetensors >= 0.8).
open_shard = partial(safe_open, backend="pread")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def write(path, x):
    x.detach().contiguous().view(torch.uint8).numpy().tofile(path)
    return dict(shape=list(x.shape), dtype=str(x.dtype), size=path.stat().st_size, sha256=digest(path))


def verify_shard(path):
    with path.open("rb") as file:
        (length,) = struct.unpack("<Q", file.read(8))
        index = json.loads(file.read(length))
        needed = {k: v for k, v in index.items() if k.startswith(("time_embedder.", "transformer_blocks.0."))}
        require(len(needed) == 16, "missing block parameter")
        if Path(str(path) + ".ranges").is_file():
            stop = 8 + length + max(v["data_offsets"][1] for v in needed.values())
            start = 0
            ranges = Path(str(path) + ".ranges").read_text().splitlines()
            for line in sorted(ranges, key=lambda s: int(s.split()[0])):
                begin, end, expected = line.split()
                if int(begin) != start:
                    continue
                file.seek(start)
                count = int(end) + 1 - start
                require(
                    count > 0 and hashlib.sha256(file.read(count)).hexdigest() == expected,
                    "checkpoint chunk hash mismatch",
                )
                start = int(end) + 1
                if start >= stop:
                    break
            require(start >= stop, "incomplete checkpoint ranges")
        hashes = {}
        for k, v in needed.items():
            begin, end = v["data_offsets"]
            file.seek(8 + length + begin)
            data = file.read(end - begin)
            require(len(data) == end - begin, k)
            hashes[k] = hashlib.sha256(data).hexdigest()
        for k, checksum in WEIGHTS.items():
            require(hashes["transformer_blocks.0.attn." + k + ".weight"] == checksum, k)
        encoded = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
        require(hashlib.sha256(encoded).hexdigest() == PARAMETERS, "wrong H3 block or timestep parameters")
        return hashes


def conditions(state, times):
    # Diffusers Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0).
    freq = torch.exp(-np.log(10000.0) * torch.arange(128, dtype=torch.float32) / 128)
    phase = times[:, None] * freq[None]
    x = torch.cat([phase.cos(), phase.sin()], -1)

    def linear(prefix, value):
        w, bias = state[prefix + ".weight"], state[prefix + ".bias"]
        require(value.dtype == bias.dtype == w.dtype, prefix)
        return F.linear(value, w, bias)

    x = F.silu(linear("time_embedder.linear_1", x))
    temb = linear("time_embedder.linear_2", x)
    y = linear("transformer_blocks.0.adaln_proj.linear", F.silu(temb).bfloat16())
    require(y.isfinite().all() and y.shape == (len(times), 96768), "modulation map")
    return temb, y.reshape(-1, 6, SHAPE[1])


@torch.no_grad()
def prepare(weights, out):
    out.mkdir(parents=True, exist_ok=True)
    require(digest(weights / "config.json") == CONFIG, "unsupported transformer configuration")
    hashes = verify_shard(weights / SHARD)
    state = {}
    with open_shard(str(weights / SHARD), framework="pt") as store:
        for k in hashes:
            if not (".attn." in k or ".ff." in k):
                state[k] = store.get_tensor(k).contiguous()
    files = {}

    def put(name, value):
        files[name] = write(out / name, value)

    x = torch.from_numpy(np.random.default_rng(20261126).standard_normal(SHAPE, dtype=np.float32)).bfloat16()
    pos = torch.from_numpy(packed_grid(32, 16, 4, 8, 8))
    put("hidden.bf16", x)
    put("positions.f32", pos)
    for k, sha in INPUTS.items():
        require(files[k]["sha256"] == sha, k + " fixture changed")
    # No condition rows. At sigma=1 both shifted schedules give t=0.
    # Video, text, audio have IDs 0, 1, 2 in the official modulation table.
    tags = torch.tensor([1] * 32 + [2] * 32 + [0] * 256, dtype=torch.long)
    times, inverse = torch.unique(
        torch.zeros(SHAPE[0], dtype=torch.float32), sorted=True, return_inverse=True
    )
    idx = 3 * inverse + tags
    put("timestep.f32", times)
    put("tags.i64", tags)
    put("adaln_indices.i64", idx)
    start = time.perf_counter_ns()
    temb, table = conditions(state, times)
    computed = time.perf_counter_ns()
    params = dict(zip(NAMES, table.unbind(1)))
    # Cache the exact BF16 1+scale once per distinct condition, then
    # index by the immutable packed sequence, never by the hidden data.
    expanded = {}
    for name, value in params.items():
        if name.startswith("scale_"):
            value = 1.0 + value
            name = "one_plus_" + name
        expanded[name] = value.index_select(0, idx)
    ready = time.perf_counter_ns()
    put("temb.f32", temb)
    put("adaln.bf16", table)
    for name, value in expanded.items():
        put(name + ".bf16", value)
    for norm in ("norm1", "norm2"):
        gain = state["transformer_blocks.0." + norm + ".weight"]
        require(gain.dtype == torch.bfloat16 and tuple(gain.shape) == (5376,), "norm width")
        put(norm + ".f32", gain.float())
    report = dict(
        repo="MiniMaxAI/MiniMax-H3",
        revision=REVISION,
        config=CONFIG,
        diffusers=DIFFUSERS,
        checkpoint=hashes,
        seed=20261126,
        synthetic_hidden=True,
        hidden=SHAPE,
        steps=1,
        modality={"video": 0, "text": 1, "audio": 2},
        packed=["text32", "audio2x16", "video4x8x8"],
        condition_rows=0,
        timestep=times.tolist(),
        eps=1e-5,
        files=files,
        state=[],
        cache=dict(
            time_embedder_mac=256 * 5376 + 5376 * 2688,
            adaln_mac=2688 * 96768,
            dtype="FP32 timestep embedding and SiLU, BF16 AdaLN projection",
            torch=torch.__version__,
            cpu_threads=torch.get_num_threads(),
            cpu_project_ns=computed - start,
            cpu_index_ns=ready - computed,
            table_bytes=table.numel() * 2,
            expanded_bytes=sum(v.numel() * 2 for v in expanded.values()),
        ),
    )
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report["cache"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    prepare(args.weights, args.out)
