"""Compare the stride-4 generator using MINI convolution with its PyTorch FP32 output."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from conv import MiniConvolutions


def crop(path, height, width):
    with Image.open(path) as image:
        if height > image.height or width > image.width:
            raise ValueError("crop exceeds input dimensions")
        left, top = (image.width - width) // 2, (image.height - height) // 2
        rgb = np.array(
            image.convert("RGB").crop((left, top, left + width, top + height))
        )
    return torch.from_numpy(rgb).permute(2, 0, 1).float()[None, None] / 255


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "selfsvd",
        "weights",
        "compiler",
        "runner",
        "target",
        "output",
        "reference",
    ):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--frame", required=True, type=Path, nargs="+", help="frames in temporal order")
    parser.add_argument("--height", type=int, default=32)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--first-layer", action="store_true")
    args = parser.parse_args()
    if min(args.height, args.width) <= 0 or args.height % 4 or args.width % 4:
        parser.error("crop dimensions must be positive multiples of four")
    sys.path.insert(0, str(args.selfsvd.resolve()))
    original_directory = Path.cwd()
    try:
        # The upstream evaluation module loads its alignment weights at import.
        os.chdir(args.selfsvd)
        from mmedit.models.backbones.basic_backbones import selfsvd_net
    finally:
        os.chdir(original_directory)

    # The stride-4 forward path never calls PWCNet. A failing sentinel checks
    # this assumption on every execution and avoids loading its unrelated weights.
    class UnusedFlow(nn.Module):
        def forward(self, *inputs):
            raise RuntimeError("this generator requests an optical flow model")

    with patch.object(selfsvd_net, "PWCNet", return_value=UnusedFlow()):
        model = selfsvd_net.SelfSVDNet(mid_channels=32, num_blocks=5).eval()
    with np.load(args.weights, allow_pickle=False) as weights:
        model.load_state_dict(
            {k: torch.from_numpy(weights[k]) for k in weights}, strict=True
        )
    lq = torch.cat([crop(path, args.height, args.width) for path in args.frame], dim=1)
    frames = lq.size(1)
    inputs = dict(
        lq=lq,
        lq_ref=crop(args.reference, args.height, args.width).repeat(1,frames,1,1,1),
        refmask=torch.zeros(1, frames, 1, args.height // 4, args.width // 4),
    )
    backend = MiniConvolutions(args.compiler, args.runner, args.target, args.output)
    with torch.no_grad():

        def forward():
            if args.first_layer:
                return model.feat_extract[0](lq[:, 0])
            return model(inputs)["out"]

        expected = forward()
        # Run the original temporal loop, residual paths, shuffle and activations.
        # Only Conv2d changes implementation between the two passes.
        layer_errors = []

        def checked_convolution(layer, x):
            result = torch.cat([backend(layer, frame) for frame in x.split(1)], dim=0)
            # Match the hardware operand rounding before checking FP32 accumulation.
            rounded = torch.nn.functional.conv2d(
                x.to(torch.bfloat16).float(),
                layer.weight.to(torch.bfloat16).float(),
                layer.bias,
                layer.stride,
                layer.padding,
                layer.dilation,
                layer.groups,
            )
            torch.testing.assert_close(result, rounded, rtol=1e-4, atol=2e-5)
            layer_errors.append((result - rounded).abs().max().item())
            return result

        with patch.object(nn.Conv2d, "forward", checked_convolution):
            actual = forward()
    if not actual.isfinite().all():
        raise ValueError("CModel produced non-finite values")
    error = actual - expected
    rmse = error.square().mean().sqrt().item()
    report = dict(
        frames=[str(path) for path in args.frame],
        reference=str(args.reference),
        weights=str(args.weights),
        shape=list(actual.shape),
        convolution_calls=len(layer_errors),
        single_frame_convolutions=backend.calls,
        max_layer_error_vs_bf16_operands=max(layer_errors),
        compiled_kernels=len(backend.programs),
        runner_cycles=backend.cycles,
        mean_abs_error=error.abs().mean().item(),
        max_abs_error=error.abs().max().item(),
        rmse=rmse,
        psnr_vs_fp32_db=-20 * math.log10(rmse) if rmse else None,
    )
    if not args.first_layer:
        report["fp32_mean_change_from_input"] = (expected - lq).abs().mean().item()
        report["mini_mean_change_from_input"] = (actual - lq).abs().mean().item()
    for name, t in (("pytorch", expected), ("mini", actual)):
        np.save(args.output / (name + ".npy"), t.numpy(), allow_pickle=False)
        if not args.first_layer:
            for index, frame in enumerate(t[0]):
                img = frame.permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().numpy()
                filename = name if frames == 1 else f"{name}_{index}"
                Image.fromarray(img).save(args.output / (filename + ".png"))
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
