"""Explicit PyTorch weight-only block INT8 Linear. No implicit conversion of BF16 models."""
import torch
from torch import nn


def scale_grid_shape(shape, block, independent_halves):
    if type(block) is not int or block <= 0 or len(shape) != 2 or min(shape) < 1:
        raise ValueError("expected a positive block and a nonempty matrix")
    n, k = shape
    if type(independent_halves) is not bool or (independent_halves and n % 2):
        raise ValueError("independent halves require an even output width")
    groups = 2 if independent_halves else 1
    return (groups * ((n // groups + block - 1) // block), (k + block - 1) // block)


class BlockLinear(nn.Module):
    """Logical INT8 [N,K] with one scale grid or two independent N halves."""

    def __init__(self, codes, scales, block, *, independent_halves=False):
        super().__init__()
        grid = scale_grid_shape(codes.shape, block, independent_halves)
        if codes.dtype != torch.int8 or scales.dtype != torch.float32 or tuple(scales.shape) != grid:
            raise ValueError("invalid block INT8 weight or FP32 scale grid")
        self.register_buffer("codes", codes)
        self.register_buffer("scales", scales)
        self.block = block
        self.independent_halves = independent_halves

    @classmethod
    def from_weight(cls, weight, block, *, independent_halves=False):
        """Quantize a floating [N,K] weight in logical row order with bounded scratch space."""
        import numpy as np
        from block_weight_quantization import quantize

        scale_grid_shape(weight.shape, block, independent_halves)
        if not weight.is_floating_point():
            raise ValueError("block quantization expects floating weights")
        weight = weight.detach()
        codes = torch.empty(weight.shape, dtype=torch.int8, device="cpu")
        scales = []
        # Only explicit independent halves restart the scale grid at N/2.
        rows = len(weight) // 2 if independent_halves else len(weight)
        for start in range(0, len(weight), rows):
            for offset in range(start, start + rows, block):
                end = min(offset + block, start + rows)
                source = weight[offset:end].float().cpu().numpy()
                if not np.isfinite(source).all():
                    raise ValueError("block quantization expects finite weights")
                stripe, scale = quantize(source, block)
                codes[offset:end] = torch.from_numpy(stripe.T)
                scales.append(scale)
        return cls(codes, torch.from_numpy(np.concatenate(scales)), block,
                   independent_halves=independent_halves)

    def forward(self, x):
        n, k = self.codes.shape
        scale = self.scales.bfloat16().float()
        scale = scale.repeat_interleave(self.block, 0).repeat_interleave(self.block, 1)
        if self.independent_halves:
            # Each half has its own tail. Cropping only after concatenation
            # would use the last scale of the first half for the second half.
            scale = scale.reshape(2, -1, scale.shape[1])[:, :n // 2, :k].reshape(n, k)
        else:
            scale = scale[:n, :k]
        weight = (self.codes.float() * scale).bfloat16()
        return nn.functional.linear(x, weight)


def direct_silu(gate):
    """Explicit FP32 gate times sigmoid with a BF16 boundary before the next product."""
    if gate.dtype != torch.bfloat16:
        raise ValueError("direct_silu expects BF16 gate values")
    wide = gate.float()
    return (wide * torch.sigmoid(wide)).bfloat16()
