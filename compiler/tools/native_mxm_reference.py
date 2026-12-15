"""CPU arithmetic reference for the native MXM reduction pipeline."""
import numpy as np


def ordered_native_gemm(x, weights, tile, lanes):
    """Round each supercell dot to FP32, sum superlanes, then accumulate K tiles."""
    if lanes < 1 or tile % lanes or x.shape[1] != weights.shape[0]:
        raise ValueError("invalid native MXM reduction geometry")
    total = np.zeros((x.shape[0], weights.shape[1]), dtype=np.float32)
    for k in range(0, x.shape[1], tile):
        partial = np.zeros_like(total)
        for start in range(k, min(k + tile, x.shape[1]), lanes):
            a = x[:, start:start+lanes].astype("f8")
            b = weights[start:start+lanes].astype("f8")
            partial += np.einsum("mr,rn->mn", a, b).astype("f4")
        total += partial
    return total
