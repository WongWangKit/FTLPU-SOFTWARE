"""Layout reference only. No model execution or CModel timing is simulated here."""
import argparse
import json
from pathlib import Path

import numpy as np


def local_transpose(data):
    # One 8x8 transpose at each SL, independently for each row block.
    return data.reshape(-1, 4, 8, 4, 8).swapaxes(2, 4).reshape(-1, 32, 32)


def indices(source_order, target_order):
    # Which original word/lane supplies each destination word/lane?
    coords = np.arange(32)
    order = np.zeros(32, dtype=int)
    for dst_bit, label in enumerate(target_order):
        order |= ((coords >> dst_bit) & 1) << source_order.index(label)
    return order


def ordinary_mem_transpose(data):
    """Use only whole-word MEM reordering, vector lane permutation and local T8."""
    rows, cols = list("abcde"), list("vwxyz")
    for row_bits, col_bits in (("abc", "vwx"), ("dvw", "aby"), ("abe", "vwz")):
        row_order = list(row_bits) + [bit for bit in rows if bit not in row_bits]
        col_order = list(col_bits) + [bit for bit in cols if bit not in col_bits]
        data = data[:, indices(rows, row_order), :][:, :, indices(cols, col_order)]
        data = local_transpose(data)
        rows = col_order[:3] + row_order[3:]
        cols = row_order[:3] + col_order[3:]
    return data[:, indices(rows, list("vwxyz")), :][:, :, indices(cols, list("abcde"))]


def diagonal_mem_transpose(data):
    scratch = local_transpose(data).reshape(-1, 32, 4, 8)
    out = np.empty_like(scratch)
    writes = np.zeros((32, 4), dtype=int)
    for phase in range(4):
        for offset in range(8):
            for source in range(4):
                dest = (source + phase) % 4
                source_row, dest_row = 8 * dest + offset, 8 * source + offset
                out[:, dest_row, dest, :] = scratch[:, source_row, source, :]
                writes[dest_row, dest] += 1
    np.testing.assert_array_equal(writes, np.ones_like(writes))
    return out.reshape(-1, 32, 32)


def main():
    root = Path(__file__).resolve().parents[2]
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--qkv", type=Path, default=root / "results/qwen3_5_0_8b_decoder_layer_prefill/package/golden.qkv_projected.bf16.bin")
    args = cli.parse_args()
    words = np.fromfile(args.qkv, "<u2").reshape(32, 6144)
    tiles = words.reshape(32, 192, 32).transpose(1, 0, 2)
    tags = np.arange(1024, dtype=np.uint16).reshape(1, 32, 32)
    for layout in (ordinary_mem_transpose, diagonal_mem_transpose):
        for data in (tags, tiles):
            np.testing.assert_array_equal(layout(data), data.transpose(0, 2, 1))
    print(json.dumps(dict(scope="layout reference", qkv_shape=list(words.shape), tiles=len(tiles),
                          bf16_words=words.size, unique_tags=tags.size,
                          ordinary_mem_local_transpose_passes=3, diagonal_mem_local_transpose_passes=1,
                          status="passed"), indent=2))


if __name__ == "__main__":
    main()
