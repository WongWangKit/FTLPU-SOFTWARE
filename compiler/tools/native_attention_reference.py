"""Independent FP32 NVX1 reference for noncausal BF16 QK/PV attention tests."""
import numpy as np

from native_mxm_reference import ordered_native_gemm
from native_vector_reference import native_exp as _exp, native_reciprocal as _reciprocal
from wan_hardware_reference import channel_sum


def native_softmax(scores, word):
    """Apply native row softmax to already scaled FP32 scores, before BF16 RNE."""
    if scores.ndim != 2 or scores.dtype != np.float32 or min(scores.shape) < 1 or word < 1:
        raise ValueError("expected nonempty FP32 score rows and a positive word width")
    half = _exp((scores - scores.max(axis=1, keepdims=True)) * np.float32(.5))
    exp = half * half
    total = channel_sum(exp, word)
    scale = np.float32(1)
    while scores.shape[1] * float(scale) > 16384:
        scale *= np.float32(.5)
    seed = _reciprocal(total * scale) * scale
    # One explicit Newton step is also present in the Kernel graph.
    return exp * (seed * (2 - total * seed))


def native_context(q, k, v, word, lanes):
    """[T,1,D] inputs, FP32 scores, BF16 probability and FP32 PV accumulator."""
    if any(a.ndim != 3 or a.shape[1] != 1 or a.dtype != np.float32 for a in (q, k, v)):
        raise ValueError("expected a single BF16 head widened to FP32")
    scores = ordered_native_gemm(q[:, 0], k[:, 0].T, word, lanes)
    scores *= np.float32(q.shape[-1] ** -.5)
    p = native_softmax(scores, word)
    bits = p.view(np.uint32)
    rounded = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) << 16
    return ordered_native_gemm(rounded.view(np.float32), v[:, 0], word, lanes)[:, None, :]
