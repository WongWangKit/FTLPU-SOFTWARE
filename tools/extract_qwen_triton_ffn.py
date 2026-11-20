"""Fetch only the pinned Qwen BF16 tensors used in the Triton FFN experiment."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from extract_qwen_moe_tiles import fetch, get_header, REPO, REV


CHECKPOINTS = {
    "dense": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17",
              "model.language_model.layers.0.mlp", 1024, 3584),
    "expert": (REPO, REV, "model.layers.0.mlp.experts.0", 2048, 768),
}


def extract(tag, directory):
    repo, revision, prefix, hidden, intermediate = CHECKPOINTS[tag]
    root = f"https://huggingface.co/{repo}/resolve/{revision}/"
    index = json.loads(fetch("model.safetensors.index.json", root=root))["weight_map"]
    provenance = dict(repo=repo, revision=revision, tensors={})
    headers = {}
    directory.mkdir(parents=True, exist_ok=True)
    for role in ("gate", "up", "down"):
        name = f"{prefix}.{role}_proj.weight"
        shard = index[name]
        if shard not in headers:
            headers[shard] = get_header(shard, root=root)
        base, entries = headers[shard]
        item = entries[name]
        shape = [hidden, intermediate] if role == "down" else [intermediate, hidden]
        if item["shape"] != shape or item["dtype"] != "BF16":
            raise ValueError(f"unexpected checkpoint shape or dtype for {name}")
        first, end = (base + offset for offset in item["data_offsets"])
        if end - first != 2 * hidden * intermediate:
            raise ValueError(f"unexpected checkpoint byte range for {name}")
        data = fetch(shard, first, end - first, root=root)
        (directory / f"{role}.bf16").write_bytes(data)
        provenance["tensors"][role] = dict(name=name, file=shard, shape=shape,
            range=[first, end - 1], sha256=sha256(data).hexdigest())
    (directory / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n",
                                               encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", choices=CHECKPOINTS)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    extract(args.checkpoint, args.output_dir)
