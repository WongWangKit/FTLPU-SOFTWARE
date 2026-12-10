"""Trace the trained generator on two native-resolution RGB inputs."""

import argparse
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn


def read_frame(path):
    with Image.open(path) as image:
        if image.size != (1280, 720):
            raise ValueError(f"expected a 1280x720 frame, got {image.size}")
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    return torch.from_numpy(pixels.transpose(2, 0, 1).copy())[None, None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("selfsvd", "weights", "frame", "reference", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    root = args.selfsvd.resolve()
    sys.path.insert(0, str(root))
    cwd = Path.cwd()
    try:
        os.chdir(root)
        from mmedit.models.backbones.basic_backbones import selfsvd_net
    finally:
        os.chdir(cwd)

    class NoFlow(nn.Module):
        def forward(self, *args):
            raise RuntimeError("the exported graph invoked optical flow")

    class Inference(nn.Module):
        def __init__(self):
            super().__init__()
            with patch.object(selfsvd_net, "PWCNet", return_value=NoFlow()):
                self.net = selfsvd_net.SelfSVDNet(mid_channels=32, num_blocks=5)
            with np.load(args.weights, allow_pickle=False) as weights:
                self.net.load_state_dict(
                    {k: torch.from_numpy(weights[k]) for k in weights}
                )

        def forward(self, frame, reference):
            mask = frame.new_zeros((1, 1, 1, 180, 320))
            return self.net(dict(lq=frame, lq_ref=reference, refmask=mask))["out"]

    args.out.mkdir(parents=True, exist_ok=True)
    frame, reference = (read_frame(p) for p in (args.frame, args.reference))
    model = Inference().eval()
    with torch.no_grad():
        expected = model(frame, reference)
        for name, tensor in (
            ("frame", frame),
            ("reference", reference),
            ("pytorch", expected),
        ):
            np.save(args.out / (name + ".npy"), tensor.numpy(), allow_pickle=False)
        torch.onnx.export(
            model,
            (frame, reference),
            args.out / "model.onnx",
            input_names=["frame", "reference"],
            output_names=["output"],
            opset_version=13,
            do_constant_folding=True,
        )


if __name__ == "__main__":
    main()
