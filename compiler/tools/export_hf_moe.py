#!/usr/bin/env python3
"""Export a standalone real HF MoE submodule to the FTLPU Kernel dialect."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoConfig
from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextSparseMoeBlock

from ftlpu_frontend import export_model


def load_moe_layer(config_path: Path, weights: Path):
    config = AutoConfig.from_pretrained(config_path, local_files_only=True)
    if config.model_type != "qwen3_next":
        raise ValueError(f"no HF MoE recognizer for {config.model_type}")
    with torch.device("meta"):
        module = Qwen3NextSparseMoeBlock(config)
    state = load_file(str(weights))
    module.load_state_dict(state, strict=True, assign=True)
    return module.eval()


def load_hidden(path: Path, width: int):
    words = np.fromfile(path, dtype="<u2")
    if not len(words) or len(words) % width:
        raise ValueError("hidden payload must contain complete little-endian BF16 rows")
    return torch.from_numpy(words.view(np.int16)).view(torch.bfloat16).reshape(1, -1, width)


def export_moe(module, hidden, output):
    """Keep the standalone operand format, but obtain its order from FX bindings."""
    export_model(module, output, example_inputs=(hidden,), materialize_inputs=True)
    abi = json.loads((output / "bindings.json").read_bytes())
    if abi["boundary"] != "qwen3_next_moe":
        raise ValueError("expected a verified Qwen3-Next MoE boundary")
    files = (output / "inputs.txt").read_text(encoding="utf8").splitlines()
    shutil.copyfile(output / "model.kernel.mlir", output / "moe.kernel.mlir")
    with (output / "operands.bf16").open("xb") as dest:
        for file in files:
            with Path(file).open("rb") as src:
                shutil.copyfileobj(src, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="local HF config directory")
    parser.add_argument("--weights", type=Path, required=True,
                        help="Safetensors state_dict of the selected HF MoE submodule")
    parser.add_argument("--hidden", type=Path, required=True, help="BF16 MoE input rows")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    module = load_moe_layer(args.config, args.weights)
    hidden = load_hidden(args.hidden, module.gate.hidden_dim)
    export_moe(module, hidden, args.output)


if __name__ == "__main__":
    main()
