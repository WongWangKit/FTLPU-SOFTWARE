"""Extract tensors used by the inference path with a weights-only PyTorch loader."""

import argparse
from pathlib import Path

import numpy as np
import torch


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)[
        "state_dict"
    ]
    tensors = {
        k.removeprefix("generator."): v.detach().numpy()
        for k, v in state.items()
        if k.startswith("generator.") and not k.startswith("generator.pwcnet.")
    }
    if not tensors:
        raise ValueError("checkpoint contains no generator tensors")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **tensors)
