"""Static, checkpoint-backed block projections. Only PyTorch operations in forward."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class BlockLinear(nn.Module):
    """Codes in [out,in] order, one scale per square [out,in] weight block."""

    def __init__(self, codes, scales, block, *, groups=1):
        super().__init__()
        if type(block) is not int or block <= 0 or codes.ndim != 2:
            raise ValueError("expected a positive block size and a matrix")
        if type(groups) is not int or groups < 1 or codes.shape[0] % groups:
            raise ValueError("output groups must be positive and evenly divide N")
        self.groups = groups
        self.block = block
        self.register_buffer("codes", codes)
        self.register_buffer("scales", scales)

    @classmethod
    def from_bf16(cls, weight, block):
        if weight.dtype != torch.bfloat16 or weight.ndim != 2 or type(block) is not int or block <= 0:
            raise ValueError("W8 conversion requires a BF16 matrix and positive block size")
        codes, scales = quantize_blocks(weight.detach().cpu().float().numpy(), block)
        return cls(torch.from_numpy(codes.T.copy()), torch.from_numpy(scales), block)

    def forward(self, x):
        n, k = self.codes.shape
        s = self.scales.bfloat16().float()
        s = s.repeat_interleave(self.block, 0).repeat_interleave(self.block, 1)
        w = (self.codes.float() * s[:n, :k]).bfloat16()
        if self.groups == 1:
            return F.linear(x, w)
        m, g = x.shape[0], self.groups
        rows = x.reshape(m, g, k).transpose(0, 1)
        matrices = w.reshape(g, n//g, k).transpose(1, 2)
        return torch.bmm(rows, matrices).transpose(0, 1).reshape(m, n)


def quantize_blocks(weight, block):
    if type(block) is not int or block <= 0:
        raise ValueError("weight block size must be a positive integer")
    n, k = weight.shape
    padded = np.pad(weight, ((0, -n % block), (0, -k % block)))
    tiles = padded.reshape(padded.shape[0] // block, block, padded.shape[1] // block, block)
    peaks = np.abs(tiles).max(axis=(1, 3))
    scales = np.where(peaks > 0, peaks / 127., 1.).astype("float32")
    codes = np.rint(tiles / scales[:, None, :, None]).clip(-127, 127).astype("int8")
    return np.ascontiguousarray(codes.reshape(padded.shape)[:n, :k].T), scales


def dequantized_nk(codes, scales, block):
    s = torch.as_tensor(scales).bfloat16().float()
    if s.ndim:
        s = s.repeat_interleave(block, 0).repeat_interleave(block, 1)[:codes.shape[1], :codes.shape[0]]
    return (torch.from_numpy(codes.T).float() * s).bfloat16().float()


def scale_attributes(scale):
    if np.ndim(scale)==0:
        return f'rhs_scale={scale:.9e}:f32'
    return 'rhs_scale=1.0:f32,rhs_block_scales=array<f32: '+', '.join(f'{s:.9e}' for s in scale.flat)+'>'
