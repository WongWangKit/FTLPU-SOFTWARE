"""Read-only byte audit of the invocation lists emitted by --emit-row-program."""

import argparse
import hashlib
import json
from pathlib import Path


def check(condition, message):
    if not condition:
        raise ValueError(message)


def child(base, name):
    path = Path(name)
    check(name and not path.anchor and ".." not in path.parts, f"bad relative path {name!r}")
    return base / path


def listing(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    check(lines and all(lines), f"empty binding in {path}")
    return [(path.parent / line).resolve(strict=True) for line in lines]


def template(package, rows, width):
    check(package.is_file() and package.stat().st_size, f"missing package {package}")
    graph = json.loads((package.parent / "graph_plan.json").read_text(encoding="utf-8"))
    out, = graph["final_output_sources"]
    check(out["index"] == 0 and out["dtype"] == "bf16" and out["shape"] == [rows, width],
          f"wrong output shape or dtype in {package}")
    files = listing(package.parent / "inputs.txt")
    bindings = sorted(graph["input_sources"], key=lambda b: b["binding_index"])
    check(len(files) == len(bindings), f"wrong template binding count in {package}")
    columns = []
    for i, b in enumerate(bindings):
        nr, nc = b["shape"]
        size = {"bf16": 2, "i8": 1, "f32": 4}[b["dtype"]]
        check(b["binding_index"] == i and nr > 0 and nc > 0 and
              files[i].stat().st_size == size * nr * nc, f"bad binding {i} in {package}")
        if b["logical_argument"] == 0:
            offset = b["source_offset"]
            check(len(b) == 6 and nr == rows and b["dtype"] == "bf16" and 0 <= offset < width
                  and (b["source_contiguous"] is False or
                       (b["source_contiguous"] is True and (rows == 1 or (offset == 0 and nc == width)))),
                  f"unsupported activation binding {i} in {package}")
            columns.append((offset, nc, i))
    end = 0
    for offset, count, _ in sorted(columns):
        check(offset == end, f"gap or duplicate at column {end} in {package}")
        end = min(offset + count, width)
    check(end == width, f"incomplete activation in {package}")
    return files, columns


def compare(actual, expected, label):
    check(len(actual) == len(expected), f"wrong byte count at {label}")
    if actual != expected:
        pos = next(i for i, (a, b) in enumerate(zip(actual, expected)) if a != b)
        raise ValueError(f"{label} differs at BF16 element {pos // 2}")


def audit(manifest, input_file, outputs=None, reference=None):
    program = json.loads(manifest.read_text(encoding="utf-8"))
    check(program["format"] == "ftlpu.row_program.v1" and program["dtype"] == "bf16",
          "expected a BF16 row program v1")
    root = child(manifest.parent, program["root"])
    rows, width = program["rows"], program["width"]
    requests = program["requests"]
    length = rows * width * 2
    check(rows > 0 and width > 0 and requests and input_file.stat().st_size == length,
          "invalid logical input extent")
    check(not reference or (outputs and reference.stat().st_size == length),
          "reference requires --outputs and a logical BF16 matrix")
    templates = {}
    seen = padding = physical_bytes = 0
    source_hash, result_hash = hashlib.sha256(), hashlib.sha256()
    with input_file.open("rb") as source:
        for i, req in enumerate(requests):
            label = f"request{i}"
            last = i == len(requests) - 1
            live, physical = req["live_rows"], req["physical_rows"]
            check(req["index"] == i and req["row"] == seen and 0 < live <= physical and
                  physical == program["tail_rows" if last else "main_rows"] and
                  (last or live == physical) and seen + live <= rows and
                  req["byte_offset"] == source.tell() and req["byte_count"] == live * width * 2,
                  f"invalid row interval at {label}")
            block = source.read(req["byte_count"])
            check(len(block) == req["byte_count"], f"short input read at {label}")
            source_hash.update(block)
            package = child(root, req["package"])
            key = (package, physical)
            if key not in templates:
                templates[key] = template(package, physical, width)
            originals, columns = templates[key]
            path = child(root, req["inputs"])
            check(path == root / label / "inputs.txt", f"wrong input list at {label}")
            files = listing(path)
            check(len(files) == len(originals), f"binding count at {label}")
            for offset, nc, j in columns:
                data = files[j].read_bytes()
                check(files[j] == (path.parent / f"input{j}.bin").resolve() and
                      len(data) == physical * nc * 2, f"wrong activation file at {label} binding {j}")
                physical_bytes += len(data)
                useful = min(nc, width - offset) * 2
                zeros = bytes(2 * nc - useful)
                for r in range(live):
                    start = (r * width + offset) * 2
                    compare(data[2*r*nc:2*(r+1)*nc], block[start:start+useful] + zeros,
                            f"{label} binding {j} row {seen+r}")
                check(not any(data[2*live*nc:]), f"nonzero padded rows at {label} binding {j}")
                files[j] = originals[j]
            check(files == originals, f"changed constant binding at {label}")
            if outputs:
                result = (outputs / label / "output0.bin").read_bytes()
                check(len(result) == physical * width * 2, f"wrong output size at {label}")
                result = result[:req["byte_count"]]
                result_hash.update(result)
                if reference:
                    with reference.open("rb") as ref:
                        ref.seek(req["byte_offset"])
                        compare(result, ref.read(len(result)), f"{label} output")
            seen += live
            padding += physical - live
    check(seen == rows and program["padding"] == padding, "incomplete row coverage or padding")
    return {"requests": len(requests), "rows": rows, "width": width, "padded_rows": padding,
            "activation_bytes": physical_bytes, "zero_padding_bytes": physical_bytes - length,
            "input_sha256": source_hash.hexdigest(),
            "output_sha256": result_hash.hexdigest() if outputs else None,
            "reference_bitwise_equal": True if reference else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="Original BF16 input")
    parser.add_argument("--outputs", type=Path, help="Directory with requestN/output0.bin")
    parser.add_argument("--reference", type=Path, help="Logical BF16 output for exact comparison")
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.manifest, args.input, args.outputs, args.reference), indent=2))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
