"""CPU arithmetic reference for the MAX planar normalization and attention kernels."""
from functools import lru_cache

import numpy as np


def fp16_ftz(x):
    with np.errstate(over="ignore", under="ignore"):
        rounded = x.astype(np.float16).astype(np.float32)
    return np.where(np.abs(x) < 2.0**-14, np.copysign(np.float32(0), x), rounded)


@lru_cache(maxsize=3)
def lut(kind):
    log2 = np.float32(np.log(2.0))
    if kind == "exp":
        origin, step, fn = -log2 / np.float32(2), log2 / np.float32(256), lambda x: np.exp(x.astype(np.float64)).astype(np.float32)
    elif kind == "rsqrt":
        origin, step, fn = np.float32(1), np.float32(3 / 256), lambda x: np.float32(1) / np.sqrt(x)
    else:
        origin, step, fn = np.float32(1), np.float32(1 / 256), lambda x: np.float32(1) / x
    left = origin + np.arange(256, dtype=np.float32) * step
    value = fn(left)
    slope = (fn(left + step) - value) / step
    return origin, step, left, slope.astype("f2").astype("f4"), value.astype("f2").astype("f4")


def lookup(x, kind):
    x = fp16_ftz(x)
    finite = np.isfinite(x)
    safe = np.where(finite, x, np.float32(1))
    if kind == "exp":
        exponent = np.rint(safe * np.float32(1 / np.log(2.0))).astype("i4")
        local = safe - exponent.astype("f4") * np.float32(np.log(2.0))
    else:
        mantissa, power = np.frexp(safe)
        power -= 1
        local = mantissa * np.float32(2)
        if kind == "rsqrt":
            odd = power % 2
            local = np.ldexp(local, odd)
            exponent = -(power - odd) // 2
        else:
            exponent = -power
    origin, step, left, slopes, values = lut(kind)
    index = np.clip(np.floor((local-origin)/step).astype("i4"), 0, 255)
    # The LUT interpolator uses one fused multiply-add before exponent restore.
    y = ((local-left[index]).astype("f8") * slopes[index] + values[index]).astype("f4")
    result = fp16_ftz(np.ldexp(y, exponent))
    if kind == "exp":
        return np.where(finite, result, np.where(x < 0, np.float32(0), x))
    return np.where(finite, result, np.float32(0))


def channel_sum(x, word):
    total = np.zeros((*x.shape[:-1], 1), dtype=np.float32)
    for i in range(0, x.shape[-1], word):
        total += np.cumsum(x[..., i:i+word], axis=-1, dtype=np.float32)[..., -1:]
    return total


def normalized(x, gain, eps, word, shift=None):
    """Use centered variance for LayerNorm and uncentered sum of squares for RMSNorm."""
    inv_width = np.float32(1 / x.shape[-1])
    if shift is not None:
        x = x - channel_sum(x, word) * inv_width
    variance = channel_sum(x*x, word) * inv_width + np.float32(eps)
    seed = np.zeros_like(variance)
    exponent = -114
    while True:
        scaled = np.maximum(variance, np.float32(max(2.0**(-14-exponent), 2.0**-149)))
        with np.errstate(over="ignore"):
            scaled = np.ldexp(np.ldexp(scaled, min(126, exponent)), max(0, exponent-126))
        seed = np.maximum(seed, np.ldexp(lookup(scaled, "rsqrt"), exponent//2))
        if 2.0**exponent >= 2.0**-14/eps or exponent == 136:
            break
        exponent = min(136, exponent+28)
    inverse = seed * (np.float32(1.5) - np.float32(.5)*((variance*seed)*seed))
    if shift is None:
        return (x * gain) * inverse
    return ((x * inverse) * gain) + shift


def grid_rope(x, grid):
    """x has shape [token, head, feature], with adjacent real/imaginary pairs."""
    pairs = x.shape[-1] // 2
    spatial = pairs // 3
    coords = np.indices(grid).reshape(3, -1)
    phase = np.concatenate([
        axis[:, None] * 10000.0**(-np.arange(n, dtype="f8")/n)
        for axis, n in zip(coords, (pairs-2*spatial, spatial, spatial)) if n
    ], axis=1)
    c = np.cos(phase).astype("f4")[:, None]
    s = np.sin(phase).astype("f4")[:, None]
    a, b = x[..., 0::2], x[..., 1::2]
    result = np.empty_like(x)
    result[..., 0::2] = a*c - b*s
    result[..., 1::2] = a*s + b*c
    return result


def probabilities(scores, scale, word):
    z = scores * np.float32(scale)
    half_exp = lookup((z - z.max(axis=-1, keepdims=True)) * np.float32(.5), "exp")
    exp = half_exp * half_exp
    total = channel_sum(exp, word)
    lut_scale = np.float32(1)
    while scores.shape[-1]*float(lut_scale)>16384:
        lut_scale *= np.float32(.5)
    seed = lookup(total*lut_scale, "reciprocal")*lut_scale
    return exp * (seed * (np.float32(2) - total*seed))
