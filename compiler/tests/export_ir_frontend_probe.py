"""Capture two local HF boundaries and verify their serialized PyTorch Export IR."""
import argparse
from pathlib import Path
import sys
import json
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler/tools"))
from export_hf_moe import load_moe_layer, load_hidden


class GlmLayer(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.layer = model.model.layers[0]
        self.rotary = model.model.rotary_emb

    def forward(self, x):
        positions = torch.arange(x.shape[1], device=x.device)[None, :]
        mask = torch.full((x.shape[1], x.shape[1]), torch.finfo(x.dtype).min,
                          device=x.device, dtype=x.dtype).triu(1)[None, None]
        return self.layer(x, attention_mask=mask, position_embeddings=self.rotary(x, positions))


def capture(key, output):
    if key == "moe":
        src = ROOT / "out/moe-first-v1/top3"
        module = load_moe_layer(src, src / "layer.safetensors")
        module.experts.config._experts_implementation = "grouped_mm"
        x = load_hidden(src / "hidden.bf16", 32)
        inputs = [x, x.flip(1).contiguous(), -x]
    else:
        src = ROOT / "out/hf-other-models-preflight-20261022-final/fixtures/glm4"
        model = AutoModelForCausalLM.from_pretrained(src / "checkpoint", local_files_only=True,
                                                     attn_implementation="eager", dtype=torch.float32)
        module = GlmLayer(model).eval()
        inputs = [model.model.embed_tokens(torch.from_numpy(np.load(src / f"input_ids_{i}.npy"))).detach()
                  for i in range(2)]
    dest = output / key
    dest.mkdir(parents=True, exist_ok=False)
    # The HF BF16 CPU alignment check calls data_ptr() on a FakeTensor.
    # Select HF's own registered fallback during capture. Eager references
    # below run under the original dispatch predicate.
    selection = patch("transformers.integrations.moe._can_use_grouped_mm", return_value=False
                      ) if key == "moe" else nullcontext()
    with selection:
        ep = torch.export.export(module, (inputs[0],), strict=False)
    torch.export.save(ep, dest / "capture.pt2")
    loaded = torch.export.load(dest / "capture.pt2")
    (dest / "capture.txt").write_text(str(loaded.graph))
    report = {"inputs": {s.arg.name: s.target for s in loaded.graph_signature.input_specs},
              "cases": []}
    for i, value in enumerate(inputs):
        expected = module(value)
        observed = loaded.module()(value)
        torch.testing.assert_close(observed, expected, rtol=1e-4, atol=1e-5)
        np.save(dest / f"input{i}.npy", value.float().numpy())
        np.save(dest / f"hf{i}.npy", expected.float().numpy())
        report["cases"].append(float((observed - expected).abs().max()))
    (dest / "capture.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("models", nargs="+", choices=["moe", "glm"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    with torch.no_grad():
        for key in args.models:
            capture(key, args.output)
