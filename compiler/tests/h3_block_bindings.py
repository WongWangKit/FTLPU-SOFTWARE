"""Decode the linked MAX program's planar binding ABI without the runtime packer."""

import csv
import re
from dataclasses import dataclass
from struct import Struct

from h3_block_link import ddr_column_extent, require


@dataclass(frozen=True)
class Binding:
    index: int
    access: int
    dtype: int
    layout: int
    shape: tuple
    size: int
    mask: int
    bank: int
    slices: tuple
    base: int
    count: int
    stride: int
    pieces: tuple


def bindings(file):
    # MAX target, 82 hardware fields, FTLPUB01 v43. Refuse a different ABI.
    data = file.read_bytes()
    require(data[:12] == b"FTLPUB01+\0\0\0" and data[20:31] == b"\x09\0ftlpu-max", "MAX v43 program required")
    cursor = 31 + 82 * 4

    def read(fmt):
        nonlocal cursor
        spec = Struct("<" + fmt)
        values = spec.unpack_from(data, cursor)
        cursor += spec.size
        return values

    _, _, count, *_ = read("Q11I")

    def decode(child=False):
        nonlocal cursor
        ix, ac, ty, layout = read("I3H")
        if layout == 44:
            read("H")
        rank, ns, mask, size, base, n, stride = read("3HQ3q")
        shape, ss = read(f"{rank}Q"), read(f"{ns}H")
        role, name, _, init, bank = read("2HQ2H")
        if init == 4:
            read("f")
        _, pages = read("16xHH28x")
        cursor += pages * 2
        (placements,) = read("I")
        cursor += placements * 16 + role + name
        (frequencies,) = read("I")
        cursor += frequencies * 4
        (pieces,) = read("I")
        require(not child or pieces == 0, "nested piece")
        return Binding(
            ix,
            ac,
            ty,
            layout,
            shape,
            size,
            mask,
            bank,
            ss,
            base,
            n,
            stride,
            tuple(decode(True) for _ in range(pieces)),
        )

    rows = [decode() for _ in range(count)]
    inputs = {b.index: b for b in rows if b.access == 0}
    (output,) = [b for b in rows if b.access == 1]
    require(len(inputs) == sum(b.access == 0 for b in rows) and output.index == 0, "invalid binding identity")
    return inputs, output


def output_labels(out):
    """Key every physical byte plane by logical row and channel word."""
    require(out.shape == (320, 5376) and out.pieces and out.dtype in (4, 5), "block output ABI")
    planes = 4 if out.dtype == 4 else 2
    addresses = {}
    offset = 0
    for p in out.pieces:
        row, col = divmod(offset, 5376)
        require(
            p.dtype == out.dtype
            and p.access == 1
            and p.shape[0] == 1
            and col % 320 == 0
            and p.shape[1] > 0
            and col + p.shape[1] <= 5376
            and p.size == planes * p.shape[1]
            and len(p.slices) == planes
            and len(set(p.slices)) == planes
            and p.stride > 0,
            "planar piece",
        )
        paired = p.layout == 41
        if paired:
            require(planes == 4 and p.mask == 3 and p.shape[1] == 640 and p.count == 1, "split O descriptor")
        else:
            require(
                p.layout == (30 if planes == 4 else 7)
                and p.mask in (1, 2)
                and p.count == (p.shape[1] + 319) // 320,
                "output descriptor",
            )
        for j in range((p.shape[1] + 319) // 320):
            side = j if paired else p.mask - 1
            physical_row = p.base if paired else p.base + j * p.stride
            require(0 <= physical_row < 2048 and p.bank in (0, 1), "output SRAM range")
            for plane, s in enumerate(p.slices):
                addr = p.bank, side, s, physical_row
                require(addr not in addresses and 0 <= s < 44, "output alias")
                addresses[addr] = (row, col // 320 + j, plane)
        offset += p.shape[1]
    require(
        offset * planes == out.size == 320 * 5376 * planes
        and len(addresses) == len(set(addresses.values())) == 320 * 17 * planes,
        "logical coverage",
    )
    return addresses


def check_views(folder, segment, info, prior):
    inputs, out = bindings(folder / "task0" / "actual.runtime.ftlpu")
    require(out.dtype == (4 if info["name"] == "attention" else 5), "unexpected output precision")
    labels = output_labels(out)
    intended = {}
    covered = {int(k): set() for k in info["edges"]}
    expected = set()
    for edge in info["bindings"]:
        v, src = edge["view"], edge["source"]
        index = v["binding_index"]
        b = inputs[index]
        planes = 4 if v["dtype"] == "f32" else 2
        col = v["source_offset"]
        width = v["shape"][1]
        physical = ddr_column_extent(col, width)
        columns = set(range(col, min(5376, col + width)))
        seen = covered[v["logical_argument"]]
        require(not seen.intersection(columns), "repeated source columns")
        seen.update(columns)
        require(
            src == info["edges"][str(v["logical_argument"])]
            and src["package"] in prior
            and src["output"] == 0
            and b.shape == (320, width)
            and v["shape"][0] == 320
            and v["dtype"] == ("f32" if src["package"] == 1 else "bf16")
            and not v["source_contiguous"]
            and b.size == 320 * width * planes
            and b.mask == 3
            and b.stride == 1
            and b.count == physical
            and not b.pieces
            and 0 <= b.base <= 2048 - physical
            and b.bank in (0, 1)
            and all(0 <= s < 44 for s in b.slices)
            and len(b.slices) == planes
            and (b.dtype, b.layout) == ((4, 30) if planes == 4 else (5, 7)),
            "linked matrix binding",
        )
        expected.add((index, src["package"], 0, col))
        for row in range(physical):
            logical = row % 320, (col + row) // 320
            for byte, s in enumerate(b.slices):
                for side in range(2):
                    key = index, b.bank, side, s, b.base + row
                    require(key not in intended, "duplicate read label")
                    intended[key] = src["package"], (*logical, byte)
    require(all(len(c) == 5376 for c in covered.values()), "incomplete source columns")
    observed = re.findall(r"^ddr_columns input(\d+) package=(\d+) output=(\d+) first=(\d+)$", segment, re.M)
    require(
        len(expected) == len(observed) == len(info["bindings"])
        and {tuple(map(int, x)) for x in observed} == expected,
        "runtime DDR edge mismatch",
    )

    n = len(intended)
    store = {}
    with (folder / "actual.ddr_handoff.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            i, bank, side, s, base, count, start = [
                int(r[k]) for k in "binding bank hemisphere slice row words ddr_address".split()
            ]
            for j in range(count):
                a = start + j * 320
                key = bank, side, s, base + j
                if r["direction"] == "store":
                    require(i == 0 and a not in store, "duplicate DDR write")
                    store[a] = labels[key]
                else:
                    p, need = intended.pop((i, *key))
                    require(
                        r["direction"] == "load" and prior[p][a] == need, "wrong producer row, word or plane"
                    )
    require(
        not intended
        and (not store if info["name"] == "res2" else set(store.values()) == set(labels.values())),
        "uncovered activation or residual",
    )
    prior[len(prior)] = store
    return dict(output_pieces=len(out.pieces), output_plane_vectors=len(labels), matched_loads=n)
