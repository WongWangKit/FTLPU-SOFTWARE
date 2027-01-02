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


def output_labels(out, allow_mirrored=False):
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
                and (p.mask in (1, 2) or allow_mirrored and p.mask == 3)
                and p.count == (p.shape[1] + 319) // 320,
                "output descriptor",
            )
        for j in range((p.shape[1] + 319) // 320):
            sides = [j] if paired else [side for side in (0, 1) if p.mask & (1 << side)]
            physical_row = p.base if paired else p.base + j * p.stride
            require(0 <= physical_row < 2048 and p.bank in (0, 1), "output SRAM range")
            for plane, s in enumerate(p.slices):
                for side in sides:
                    addr = p.bank, side, s, physical_row
                    require(addr not in addresses and 0 <= s < 44, "output alias")
                    addresses[addr] = (row, col // 320 + j, plane)
        offset += p.shape[1]
    require(
        offset * planes == out.size == 320 * 5376 * planes
        and len(set(addresses.values())) == 320 * 17 * planes
        and (allow_mirrored or len(addresses) == 320 * 17 * planes),
        "logical coverage",
    )
    return addresses



def retained_input_layout(source, inputs, part):
    """Resolve the input copy that must survive the attention invocation."""
    rows, expected = {}, set()
    for edge in part["input_reuse"]:
        src, dst = edge["source"], edge["view"]
        si, ti = src["binding_index"], dst["binding_index"]
        a, b = source[si], inputs[ti]
        start = src["source_offset"]
        require(
            part["name"] == "res1" and edge["package"] == 0 and edge["mask"] == b.mask == 2
            and dict(dst, binding_index=si) == src and src["shape"] == [320, 320]
            and src["logical_argument"] == 0 and src["dtype"] == "bf16" and not src["source_contiguous"]
            and 0 <= start < 5376 and start % 320 == 0 and a.mask == 3
            and (a.bank, a.slices, a.base) == (b.bank, b.slices, b.base)
            and a.bank in (0, 1) and len(a.slices) == 2 and 0 <= a.base <= 2048 - 320
            and all(not p.pieces and p.shape == (320, 320) and p.dtype == 5 and p.layout == 7
                    and p.size == 204800 and p.stride == 1 and p.count == 320 for p in (a, b)),
            "invalid retained input binding",
        )
        expected.add((ti, 0, si, b.mask, 1))
        for byte, sl in enumerate(a.slices):
            for r in range(320):
                addr = a.bank, 1, sl, a.base + r
                require(0 <= sl < 44 and addr not in rows, "alias in retained input")
                rows[addr] = r, start // 320, byte
    require(len(expected) == len(part["input_reuse"]) == 17 and len(set(rows.values())) == 10880,
            "incomplete skip input")
    return rows, expected


def verify_resident_layout(inputs, output, info, history, package):
    """Require address identity between actual linked macros, including both
    copies of a mirrored skip and all 80-row slices of the terminal edge."""
    require(output.dtype == (4 if info["name"] == "attention" else 5), "output precision")
    labels = output_labels(output, allow_mirrored=True)
    history[package] = labels
    expected = set()
    covered = {int(k): set() for k in info["edges"]}
    matched = set()
    for edge in info["bindings"]:
        v, src = edge["view"], edge["source"]
        index = v["binding_index"]
        b = inputs[index]
        planes = 4 if v["dtype"] == "f32" else 2
        start, column = divmod(v["source_offset"], 5376)
        height, width = v["shape"]
        extent = ddr_column_extent(column, width) // 320
        producer = src["package"]
        arg = v["logical_argument"]
        require(
            src == info["edges"][str(arg)] and src["output"] == 0 and producer < package
            and v["dtype"] == ("f32" if producer == 1 else "bf16")
            and not v["source_contiguous"]
            and height in (320, 80) and start % height == 0 and start + height <= 320
            and b.shape == (height, width) and b.size == height * width * planes
            and b.mask in (1, 2, 3) and not b.pieces and b.bank in (0, 1)
            and b.stride == 1 and b.count == extent * height
            and len(b.slices) == planes
            and (b.dtype, b.layout) == ((4, 30) if planes == 4 else (5, 7)),
            "invalid resident matrix view",
        )
        expected.add((index, producer, 0, start, column, int(producer != 2 or package == 5)))
        prior = history[producer]
        for word in range(extent):
            for r in range(height):
                logical = (start + r, column // 320 + word)
                require(logical not in covered[arg], "duplicated logical row or column")
                covered[arg].add(logical)
                for byte, s in enumerate(b.slices):
                    for side in range(2):
                        if not b.mask & (1 << side):
                            continue
                        key = b.bank, side, s, b.base + word * height + r
                        require(key not in matched and prior.get(key) == (*logical, byte),
                                f"SRAM identity mismatch {info['name']} {arg} {logical} {key}")
                        matched.add(key)
    require(all(len(s) == 320 * 17 for s in covered.values()), "incomplete resident coverage")
    return expected, matched


def check_resident_views(folder, segment, info, history, package):
    inputs, output = bindings(folder / "task0" / "actual.runtime.ftlpu")
    expected, matched = verify_resident_layout(inputs, output, info, history, package)
    labels = history[package]
    observed = re.findall(
        r"^resident_columns input(\d+) package=(\d+) output=(\d+) row=(\d+) first=(\d+) last=([01])$",
        segment, re.M,
    )
    require(len(expected) == len(observed) == len(info["bindings"])
            and {tuple(map(int, x)) for x in observed} == expected, "runtime SRAM reference mismatch")
    skip = re.findall(r"^resident_input input(\d+) package=(\d+) binding=(\d+) mask=(\d+) last=([01])$",
                      segment, re.M)
    if "input_reuse" in info:
        source, _ = bindings(folder.parent / "msa" / "task0" / "actual.runtime.ftlpu")
        kept, active = retained_input_layout(source, inputs, info)
        require(not matched.intersection(kept) and {tuple(map(int, x)) for x in skip} == active
                and len(skip) == len(active), "invalid skip input references")
    else:
        require(not skip, "unplanned retained input")
    require(not (folder / "actual.ddr_handoff.tsv").exists(), "unexpected DDR fallback")
    return dict(transport="sram", bindings=len(observed), matched_resident_words=len(matched),
                exported_words=len(labels), load_words=0, store_words=0,
                **(dict(retained_inputs=len(skip), retained_planes=len(kept)) if skip else {}))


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
