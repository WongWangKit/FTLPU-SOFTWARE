"""Logical W8 [K,N] codes, with a scale per [N,K] block before BF16 rounding."""
import numpy as np
import torch


def quantize(weight, block):
    if not block:
        from import_hf_decoder_layer import quantize_linear
        return quantize_linear(weight)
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
