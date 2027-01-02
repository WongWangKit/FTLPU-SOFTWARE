"""Shared FL2VA coordinates for the DiT input boundary."""
import numpy as np


def packed_grid(text_rows, audio_steps, frames, height, width):
    """FL2VA t2va layout without keyframes; height/width count post-patch rows."""
    def spatial(n):
        ratio = n / np.sqrt(height * width)
        return 32 * np.linspace((1-ratio)/2, (1+ratio)/2, n, endpoint=False)
    heights, widths = spatial(height), spatial(width)
    positions = [(t, 0, 0) for t in range(text_rows)]
    positions += [(text_rows+i, 0, w) for w in (widths[0], widths[-1]) for i in range(audio_steps)]
    spans = np.resize([1,4,4,4,4], frames) * (5/3)
    times = text_rows + np.r_[0., np.cumsum(spans[:-1])]
    positions += [(t, h, w) for t in times for h in heights for w in widths]
    return np.array(positions, dtype=np.float32)
