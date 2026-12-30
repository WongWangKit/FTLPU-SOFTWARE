"""Bind a six-part H3 acceptance run to its exact logical inputs and W8 scales.

Compare the exported logical INT8 bytes plus FP32 N-major scale bits against
the independently quantized block in h3_block_reference. The CPU reference
is used only after compilation. It cannot supply intermediate activations.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from h3_block_link import EXPECTED, STAGES, load, require, sha


def check_weight(bundle, kernel, record, name, k, n, reference):
    idx = record["index"]
    two = name == "ff.net.0.proj"
    require(
        record["type"] == f"tensor<{k}x{n}xi8>"
        and record["block_size"] == 320
        and bool(record.get("independent_halves")) == two,
        f"{name} W8 ABI",
    )
    path = bundle / record["file"]
    require(
        sha(path) == record["sha256"] and path.stat().st_size == record["bytes"] == n * k, f"{name} buffer"
    )
    raw = np.memmap(path, dtype=np.int8, mode="r", shape=(k, n))
    (line,) = [
        s
        for s in kernel.splitlines()
        if "ftlpu.kernel.matmul" in s and f", %arg{idx})" in s and "rhs_block_scales=" in s
    ]
    # Independent halves take their grid directly from the target word
    # width. Other projections carry an explicit rhs_block_size.
    require(("ftlpu.rhs_independent_halves" in line) == two, name + " independent halves")
    if two:
        require("rhs_block_size=" not in line, name + " ambiguous implicit scale grid")
    else:
        require("rhs_block_size=320:i64" in line, name + " scale grid")
    body = re.search(r"rhs_block_scales=array<f32: ([^>]+)>", line)
    require(body is not None, name + " missing scale table")
    values = np.asarray(body[1].split(","), dtype="<f4").reshape(record["scale_shape"])
    require(np.isfinite(values).all() and (values > 0).all(), name + " invalid scale")
    groups = 2 if two else 1
    width = n // groups
    rows = (width + 319) // 320
    require(values.shape == (groups * rows, (k + 319) // 320), name + " wrong number of scales")
    hashes = []
    for group in range(groups):
        for col in range(0, width, 320):
            i = group * width + col
            data = raw[:, i : i + min(320, width - col)]
            hashes.append(hashlib.sha256(data.tobytes() + values[len(hashes)].tobytes()).hexdigest())
    digest = hashlib.sha256("".join(hashes).encode()).hexdigest()
    require(dict(stripes=len(hashes), digest=digest) == reference[name], name + " W8 or scale mismatch")
    return dict(bytes=raw.size, scales=values.size, stripes=len(hashes), digest=digest)


def check_compressed_inputs(folder, info, fixture):
    """Prove the constant row groups including all final partial words."""
    stage = info["name"]
    filenames = {
        "msa": {0: "hidden.bf16", 1: "norm1.f32", 2: "one_plus_scale_msa.bf16", 3: "shift_msa.bf16"},
        "res1": {0: "hidden.bf16", 2: "gate_msa.bf16"},
        "mlp": {1: "norm2.f32", 2: "one_plus_scale_mlp.bf16", 3: "shift_mlp.bf16"},
        "res2": {2: "gate_mlp.bf16"},
    }.get(stage)
    if not filenames:
        return {}
    device = folder / "device"
    srcs = load(device / "graph_plan.json")["input_sources"]
    listing = (folder / "launch.txt").read_text().splitlines()
    counts = {}
    policy = folder / "residency.json"
    segmented = {x["argument"] for x in load(policy)["broadcast"] if "tail_start" in x} if policy.exists() else set()
    for arg, name in filenames.items():
        element = "<f4" if name.endswith(".f32") else "<u2"
        raw = np.fromfile(fixture / name, dtype=element).reshape(-1, 5376)
        if element == "<f4" and (folder / "bundle" / f"runtime_arg{arg}.bin").stat().st_size == 2 * raw.size:
            element = "<u2"
            words = raw.view("<u4")
            require(not np.any(words & 65535), "lossy gain conversion")
            raw = (words >> 16).astype(element)
        height = 80 if stage == "res2" and arg not in segmented else len(raw)
        repeat = (16 if stage == "res2" else 32) if arg >= 2 else 1
        # This is an independent check against the logical modality map.
        runs = (32, 32, 256) if arg in segmented else (repeat,) * (height // repeat)
        require(sum(runs) == height, "incomplete row map")
        covered = set()
        total = 0
        for binding in srcs:
            if binding["logical_argument"] != arg:
                continue
            i = binding["binding_index"]
            row, col = divmod(binding["source_offset"], 5376)
            source = f"{stage}/input{i}.bin"
            keep = [ref for ref in info.get("input_reuse", ()) if ref["view"] == binding]
            if keep:
                (link,) = keep
                origin = link["source"]["binding_index"]
                source = f'@sram-input:0:{origin}:{link["mask"]}'
                require(sha(device / f"input{i}.bin") == sha(folder.parent / "msa" / "device" / f"input{origin}.bin"),
                        "different inputs for retained skip")
            require(
                (row, col) not in covered and row % height == 0 and col % 320 == 0
                and row + height <= len(raw) and col < 5376
                and binding["dtype"] == ("f32" if element == "<f4" else "bf16")
                and binding["shape"] == [len(runs), 320]
                and listing[i] == source, f"{stage} arg{arg} wrong source view"
            )
            covered.add((row, col))
            live = min(320, 5376 - col)
            expected = np.zeros((height, 320), dtype=element)
            expected[:, :live] = raw[row:row + height, col:col + live]
            if height == 1:
                # The gain view repeats its last logical element. Its
                # matching feature lanes are zero and never reduced.
                expected[:, live:] = expected[:, live - 1:live]
            image = device / f"input{i}.bin"
            expected_small = expected[np.cumsum((0, *runs[:-1]))]
            require(image.read_bytes() == expected_small.tobytes() and
                    np.repeat(expected_small, runs, axis=0).tobytes() == expected.tobytes(),
                    f"{stage} arg{arg} incorrect replication or padding at {row},{col}")
            if not keep:
                total += image.stat().st_size
        require(len(covered) == (len(raw) // height) * 17, "missing physical constants")
        counts[name] = total
    return counts


def audit(compiled, fixture, reference):
    manifest = load(fixture / "manifest.json")
    cpu = load(reference / "reference.json")
    launch = load(compiled / "launch.json")
    require(
        manifest["revision"] == cpu["revision"]
        and manifest["files"]["hidden.bf16"]["sha256"] == cpu["input"]
        and manifest["timestep"] == [0]
        and not manifest["state"],
        "fixture",
    )
    require([s["name"] for s in launch["parts"]] == STAGES, "stage order")
    for item, info in manifest["files"].items():
        require(sha(fixture / item) == info["sha256"], item)
    matrices = {
        "attention": [
            (4, "attn.to_q", 5376, 7168),
            (5, "attn.to_k", 5376, 7168),
            (6, "attn.to_v", 5376, 7168),
            (7, "attn.to_out.0", 7168, 5376),
        ],
        "ffn": [(1, "ff.net.0.proj", 5376, 28672), (2, "ff.net.2", 14336, 5376)],
    }
    pinned = {
        "msa": ["hidden.bf16", "norm1.f32", "one_plus_scale_msa.bf16", "shift_msa.bf16"],
        "attention": [None, None, "positions.f32", None],
        "res1": ["hidden.bf16", None, "gate_msa.bf16"],
        "mlp": [None, "norm2.f32", "one_plus_scale_mlp.bf16", "shift_mlp.bf16"],
        "ffn": [None],
        "res2": [None, None, "gate_mlp.bf16"],
    }
    report = {}
    layout, resident = {}, {}
    for ordinal, part in enumerate(launch["parts"]):
        name = part["name"]
        folder = compiled / name
        bundle = folder / "bundle"
        device = folder / "device"
        module = bundle / "bound.kernel.mlir"
        kernel = module.read_text(encoding="utf8")
        require(
            sha(module) == part["kernel"]
            and sha(device / "plan.mlir") == part["plan"]
            and sha(device / "model.ftlpum") == part["package"],
            name + " compilation identity",
        )
        with (device / "plan.mlir").open(encoding="utf8") as stream:
            require("ftlpu.plan.word_lanes = 320 : i64" in stream.readline(), name + " target word width")
        records = load(bundle / "bindings.json")["operands"]
        require(
            len(records) == len(pinned[name]) + len(matrices.get(name, []))
            and [r["index"] for r in records] == list(range(len(records))),
            name + " operand manifest",
        )
        for i, item in enumerate(pinned[name]):
            if item in ("norm1.f32", "norm2.f32") and records[i]["type"] == "tensor<5376xbf16>":
                key = f"transformer_blocks.0.{item.split('.')[0]}.weight"
                file = bundle / f"runtime_arg{i}.bin"
                values = np.fromfile(file, "<u2").astype("<u4") << 16
                require(sha(file) == manifest["checkpoint"][key] and
                        values.tobytes() == (fixture / item).read_bytes(), f"{name} gain not lossless")
            elif item:
                require(
                    sha(bundle / f"runtime_arg{i}.bin") == manifest["files"][item]["sha256"],
                    f"{name} arg{i} is not the original {item}",
                )
            elif i in EXPECTED[ordinal]:
                dynamic = bundle / f"runtime_arg{i}.bin"
                require(
                    not any(dynamic.read_bytes())
                    and dynamic.stat().st_size == 320 * 5376 * (4 if name == "res1" else 2),
                    f"{name} non-placeholder edge",
                )
            else:
                require(name == "attention" and i in (0, 1), "unknown extra input")
                raw = np.fromfile(bundle / records[i]["file"], "<u4")
                key = f"transformer_blocks.0.attn.norm_{'qk'[i]}.weight"
                require(
                    len(raw) == 128
                    and not np.any(raw & 65535)
                    and hashlib.sha256((raw >> 16).astype("<u2").tobytes()).hexdigest()
                    == manifest["checkpoint"][key],
                    key,
                )
        for i, key, k, n in matrices.get(name, []):
            report[key] = check_weight(bundle, kernel, records[i], key, k, n, cpu["quantization"])
        require(
            {int(i): v["package"] for i, v in part["edges"].items()} == EXPECTED[ordinal],
            f"{name} incoming edges",
        )
        require(sha(folder / "launch.txt") == launch["sources"][name + "/launch.txt"], name + " input list")
        for file in ("task0.ftlpu", "model.ftlpum", "graph_plan.json", "tasks.json"):
            require(sha(device / file) == launch["sources"][name + "/" + file], name + " " + file)
        if launch.get("transport") == "sram":
            from h3_block_bindings import bindings, verify_resident_layout
            inputs, output = bindings(device / "task0.ftlpu")
            expected, matched = verify_resident_layout(inputs, output, part, layout, ordinal)
            if "input_reuse" in part:
                from h3_block_bindings import retained_input_layout
                old, _ = bindings(compiled / "msa" / "device" / "task0.ftlpu")
                retained, _ = retained_input_layout(old, inputs, part)
                require(not set(retained).intersection(matched), "skip aliases O")
            resident[name] = dict(
                words=len(matched), bindings=len(expected),
                source_bytes=check_compressed_inputs(folder, part, fixture),
            )
    return dict(
        **({"resident": resident} if resident else {}),
        revision=manifest["revision"],
        launch=sha(compiled / "launch.json"),
        fixture=sha(fixture / "manifest.json"),
        reference=sha(reference / "reference.json"),
        weights=report,
        w8_bytes=sum(r["bytes"] for r in report.values()),
        scale_values=sum(r["scales"] for r in report.values()),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("compiled", "fixture", "reference", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args()
    result = audit(args.compiled, args.fixture, args.reference)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("Matched", result["w8_bytes"], "W8 codes and", result["scale_values"], "FP32 scales")
