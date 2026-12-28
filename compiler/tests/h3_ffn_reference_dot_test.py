"""Check native_reference against an integer oracle for BF16 MXM and FP32 spills."""
import argparse
import ctypes
from pathlib import Path

import numpy as np


# H3 W2, global row 1378, column 3709, K=3360..3375. Lane 12 survives
# alignment in MXM but vanishes in a sequential binary64 sum at a midpoint.
ACTIVATION = [
    0xc126, 0xc00c, 0xbe9a, 0xbf4d, 0x4301, 0x3e61, 0x3fa6, 0x4307,
    0xc2bb, 0x3f40, 0x3fd9, 0xc26d, 0x2785, 0xb9e4, 0x4164, 0xbe18,
]
WEIGHT = [
    0x3d74, 0x3d74, 0x3e9e, 0x3e37, 0x3cc3, 0xbe06, 0xbd74, 0x3e06,
    0xbddb, 0x3d74, 0xbcc3, 0x0000, 0xbeab, 0x0000, 0x3d92, 0x3d12,
]


def units(bits, fraction):
    """Integer multiples of 2^-133 for BF16, or 2^-149 for FP32."""
    bits = int(bits)
    exponent = (bits >> fraction) & 255
    if exponent == 255:
        raise ValueError("only finite values are supported")
    significand = bits & ((1 << fraction) - 1)
    if exponent:
        significand = (significand + (1 << fraction)) << (exponent - 1)
    elif fraction == 7 and significand:
        raise ValueError("subnormal BF16 input")
    return -significand if bits >> (fraction + 8) else significand


def fp32(value, fractional_bits):
    """Round a signed integer times 2^-fractional_bits, ties to even."""
    magnitude = abs(value)
    shift = max(magnitude.bit_length() - 24, fractional_bits - 149)
    q, r = divmod(magnitude, 1 << shift)
    if 2 * r > 1 << shift or (2 * r == 1 << shift and q & 1):
        q += 1
    # The implicit bit of q supplies one exponent unit. A rounding carry
    # raises the exponent in the same addition, including at min normal.
    result = ((shift - fractional_bits + 149) << 23) + q
    if result >= 0x7f800000:
        raise OverflowError("unexpected FP32 overflow")
    return result | ((value < 0) << 31)


def dot16(products):
    # Each product is integral in units of 2^-266. Retain bits 58..0
    # relative to the largest magnitude, truncating before signed addition.
    shift = max(0, max(abs(x).bit_length() for x in products) - 59)
    total = sum(-(abs(x) >> shift) if x < 0 else x >> shift for x in products)
    return fp32(total << shift, 266)


def add(a, b):
    return fp32(units(a, 23) + units(b, 23), 149)


def project(row, column, page):
    products = [x * w for x, w in zip(row, column)]
    total = 0
    for p in range(0, len(row), page):
        spill = 0
        for t in range(p, min(p + page, len(row)), 320):
            tile = 0
            for start in range(t, min(t + 320, len(row)), 16):
                tile = add(tile, dot16(products[start:start + 16]))
            spill = add(spill, tile)
        total = add(total, spill)
    return total


def wide(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def samples():
    # real dot, three-term midpoint, cancellation before a tiny term,
    # positive and negative zero. Negated and zero weights cover both signs.
    x = np.zeros((4, 16), dtype=np.uint16)
    x[0] = ACTIVATION
    x[1, :3] = [0x3f80, 0x3440, 0xa400]  # 1 + 3*2^-24 - 2^-55
    x[2, :4] = [0x3f80, 0xbf80, 0x2200, 0x2200]  # two terms below 2^-58
    x[3, 1::2] = 0x8000
    w = np.full((16, 8), 0x3f80, dtype=np.uint16)
    w[:, 0] = WEIGHT
    w[:, 2] = w[:, 0] ^ 0x8000
    w[:, 3] = 0xbf80
    w[:, 4:6] = [0x0000, 0x8000]
    w[2, 6] = 0
    w[:, 7] = WEIGHT
    w[12, 7] = 0
    yield "midpoints", x, w, 320, {
        (0, 0): 0x41f546db, (0, 2): 0xc1f546db, (0, 7): 0x41f546dc,
        (1, 1): 0x3f800001, (1, 6): 0x3f800002, (2, 1): 0, (3, 3): 0,
    }

    x = np.zeros_like(x)
    x[0, 0] = 0x0080
    x[1, :3] = [0x3f80, 0xbf80, 0x2280]  # smallest retained unit
    x[2, :3] = [0x7f7f, 0xff7f, 0x0080]
    x[3, :3] = [0x3f80, 0xbf80, 0xa27f]  # just below that unit
    w = np.tile(np.array([0x3f80, 0x0080, 0x3a80, 0x3400,
                          0x3380, 0x3381, 0xbf80, 0x8000], np.uint16), (16, 1))
    yield "exponents", x, w, 320, {
        (0, 1): 0, (0, 2): 0x2000, (0, 3): 1, (0, 4): 0, (0, 5): 1,
        (1, 0): 0x22800000, (2, 0): 0, (3, 0): 0,
    }

    rng = np.random.default_rng(13783709)

    def random_bits(shape):
        e = rng.integers(1, 165, size=shape, dtype=np.uint16)
        m = rng.integers(0, 256, size=shape, dtype=np.uint16)
        return ((m & 128) << 8) | (e << 7) | (m & 127)

    yield "lanes", random_bits((8, 976)), random_bits((976, 16)), 640, {}
    # Same operands, distinct page groupings. The final 2816-row page
    # includes a partial 320-row tile, like the H3 down projection.
    x = random_bits((4, 14336))
    w = random_bits((14336, 8))
    x[0] = 0
    x[0, [0, 11520, 14335]] = [0x4b80, 0xcb80, 0x3f00]
    w[:, 0] = 0x3f80
    yield "W2", x, w, 3840, {(0, 0): 0}
    yield "one-page", x, w, 14400, {(0, 0): 0x3f000000}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--library", type=Path, required=True)
    args = cli.parse_args()
    dot = ctypes.CDLL(str(args.library.resolve())).native_reference
    matrix = np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS")
    dot.argtypes = [matrix] * 3 + [ctypes.c_int] * 4
    dot.restype = ctypes.c_int
    for name, x, w, page, expected in samples():
        rows = [[units(v, 7) for v in r] for r in x]
        cols = [[units(v, 7) for v in c] for c in w.T]
        ref = np.array([[project(r, c, page) for c in cols] for r in rows], np.uint32)
        for index, bits in expected.items():
            if ref[index] != bits:
                raise AssertionError(f"{name}{index} oracle {ref[index]:08x} != {bits:08x}")
        output = np.full(ref.shape, np.nan, np.float32)
        rc = dot(wide(x), wide(w), output, len(rows), x.shape[1], len(cols), page)
        if rc:
            raise RuntimeError(f"{name} native_reference returned {rc}")
        actual = output.view(np.uint32)
        different = np.argwhere(actual != ref)
        if len(different):
            i, j = different[0]
            raise AssertionError(f"{name}[{i},{j}] {actual[i,j]:08x} != {ref[i,j]:08x}"
                                 f" ({len(different)} mismatches)")
        print(f"{name} {ref.size} FP32 results passed")


if __name__ == "__main__":
    main()
