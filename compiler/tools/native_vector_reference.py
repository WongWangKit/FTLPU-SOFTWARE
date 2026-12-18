"""Independent NVX1 arithmetic shared by attention and gated FFN checks."""
import numpy as np


def native_exp(x):
    # Range reduction and the 64 Q25 coefficients of native VXM bank 0.
    exponent = np.rint(x * np.float32(np.log2(np.e)))
    local = x - exponent * np.float32(np.log(2))
    left = np.floor((local + np.float32(.5)) * 64) / 64 - np.float32(.5)
    base = np.floor(np.exp(left.astype(np.float64)) * 2**25 + .5) / 2**25
    dx = local - left
    cubic = ((np.float32(1/6) * dx + np.float32(.5)) * dx + 1) * dx + 1
    return np.ldexp((base * cubic).astype(np.float32), exponent.astype(np.int32))


def native_reciprocal(x):
    # Positive FP32 denominators. Interpolate the normalized mantissa in Q15,
    # then perform the FP32 refinement internal to the reciprocal instruction.
    mantissa, power = np.frexp(x)
    mantissa *= 2
    left = np.floor(mantissa.astype(np.float64) * 64) / 64
    offset = mantissa - left
    intercept = np.floor(32768 / left + .5)
    slope = np.floor(32768 / (left * left) + .5)
    y = (np.rint(intercept - slope * offset) / 32768).astype(np.float32)
    return np.ldexp(y * (2 - mantissa * y), 1 - power)


def native_silu(x):
    """FP32 result before the graph's explicit BF16 rounding point."""
    if x.dtype != np.float32:
        raise ValueError("expected FP32 input")
    half = native_exp(-np.abs(x * np.float32(.5)))
    t = half * half
    denom = 1 + t
    seed = native_reciprocal(denom)
    numerator = np.maximum(x, x * t) + np.float32(0)
    return numerator * (seed * (2 - denom * seed))
