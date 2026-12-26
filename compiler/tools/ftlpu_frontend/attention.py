"""Exportable attention operations. Each rounding boundary is explicit in ATen."""
import math

import torch


def head_rms_norm(x, gain, epsilon):
    """Normalize rows in FP32, widening BF16 activations before the reduction."""
    if (x.ndim != 2 or gain.shape != x.shape[-1:] or x.dtype != torch.bfloat16
            or gain.dtype != torch.float32):
        raise ValueError("head_rms_norm expects BF16 [rows,D] and FP32 gain [D]")
    if type(epsilon) not in (float, int) or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("expected positive finite RMSNorm epsilon")
    return torch.nn.functional.rms_norm(x.float(), (x.shape[-1],), gain, float(epsilon))


def multi_axis_rope(x, positions, frequencies_per_axis, theta):
    """Apply split-half rotary embeddings, retaining the unrotated BF16 suffix."""
    if (x.ndim != 3 or positions.ndim != 2 or x.shape[0] != positions.shape[0]
            or x.dtype != torch.float32 or positions.dtype != torch.float32):
        raise ValueError("multi_axis_rope expects FP32 [S,H,D] and FP32 positions [S,A]")
    count = frequencies_per_axis
    if type(count) is not int or count <= 0 or not 0 < 2 * positions.shape[1] * count <= x.shape[-1]:
        raise ValueError("rotary frequencies must fit the head dimension")
    if type(theta) not in (float, int) or not math.isfinite(theta) or theta <= 1:
        raise ValueError("expected a finite rotary base greater than one")
    half = positions.shape[1] * count
    exponents = torch.arange(count, dtype=torch.float32, device=positions.device) / count
    frequencies = torch.reciprocal(float(theta) ** exponents)
    angles = (positions.unsqueeze(-1) * frequencies).reshape(x.shape[0], 1, half).repeat(1, 1, 2)
    cosine, sine = angles.cos().bfloat16(), angles.sin().bfloat16()
    value = x.bfloat16()
    front = value[..., :2 * half]
    swapped = torch.cat((-front[..., half:], front[..., :half]), dim=-1)
    return torch.cat((front * cosine + swapped * sine, value[..., 2 * half:]), dim=-1)


def attention_bshd(q, k, v):
    """Unmasked attention in token-major order, with BF16 probabilities and output."""
    if (any(t.ndim != 4 or t.dtype != torch.bfloat16 for t in (q, k, v))
            or q.shape[0] != k.shape[0] or q.shape[2:] != k.shape[2:]
            or k.shape[:3] != v.shape[:3] or q.shape[-1] % 32 or v.shape[-1] % 32):
        raise ValueError("expected compatible BF16 [B,S,H,D] tensors with 32-aligned widths")
    qh, kh = q.transpose(1, 2).float(), k.transpose(1, 2).float()
    scores = qh @ kh.transpose(-2, -1)
    probabilities = (scores * (q.shape[-1] ** -.5)).softmax(dim=-1).bfloat16()
    context = probabilities.float() @ v.transpose(1, 2).float()
    return context.bfloat16().transpose(1, 2)
