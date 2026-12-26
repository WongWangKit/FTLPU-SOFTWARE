"""Explicit checkpoint-backed INT8 and E4M3FN weight-only projections."""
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
    """Weights [N,K]. Independent W8 halves and separate FP8 input groups are distinct."""

    def __init__(self, codes, scales, block, *, independent_halves=False, groups=1):
        super().__init__()
        grid = scale_grid_shape(codes.shape, block, independent_halves)
        fp8 = codes.dtype == torch.float8_e4m3fn and scales.dtype == torch.float8_e8m0fnu
        w8 = codes.dtype == torch.int8 and scales.dtype == torch.float32
        if type(groups) is not int or groups <= 0 or codes.shape[0] % groups:
            raise ValueError("invalid projection groups")
        if (not (fp8 or w8) or tuple(scales.shape) != grid or (w8 and groups != 1)
                or (fp8 and (independent_halves or block != 32 or codes.shape[0] % (groups*64)
                             or codes.shape[1] % 32))):
            raise ValueError("invalid block weight or scale grid")
        self.groups = groups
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

    def forward(self, x, *, output_dtype=torch.bfloat16):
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
        if output_dtype == torch.float32:
            # Widen both rounded BF16 operands before the dot. Casting its
            # BF16 output to FP32 would already have lost accumulator bits.
            if self.codes.dtype != torch.int8 or self.groups != 1:
                raise ValueError("FP32 output requires an ungrouped INT8 projection")
            if x.dtype != torch.bfloat16:
                raise ValueError("FP32 block Linear requires a BF16 activation")
            return nn.functional.linear(x.float(), weight.float())
        if output_dtype != torch.bfloat16:
            raise ValueError("expected BF16 or FP32 block Linear output")
        if self.groups == 1:
            return nn.functional.linear(x, weight)
        m, g = x.shape[0], self.groups
        rows = x.reshape(m, g, k).transpose(0, 1)
        matrices = weight.reshape(g, n//g, k).transpose(1, 2)
        return torch.bmm(rows, matrices).transpose(0, 1).reshape(m, n)


def direct_silu(gate):
    """Explicit FP32 gate times sigmoid with a BF16 boundary before the next product."""
    if gate.dtype != torch.bfloat16:
        raise ValueError("direct_silu expects BF16 gate values")
    wide = gate.float()
    return (wide * torch.sigmoid(wide)).bfloat16()
