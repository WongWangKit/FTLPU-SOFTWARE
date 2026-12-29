"""Package an ordered edge manifest and inputs. No activation files cross stages.

Only the logical graph supplies the producer and output ordinal. The column
offset must come from the compiler and agree with a checked Plan view.
The runtime proves every single byte-lane label against real committed stores.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import tarfile

STAGES = ["msa", "attention", "res1", "mlp", "ffn", "res2"]
EXPECTED = [{}, {3: 0}, {1: 1}, {0: 2}, {0: 3}, {0: 2, 1: 4}]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def ddr_column_extent(first, width):
    """Rows per plane for the S320 matrix view, including the final physical word."""
    remaining = 5376 - first
    live = min(width, remaining)
    physical = (live + 319) // 320 * 320
    require(
        0 <= first < 5376
        and first % 320 == 0
        and live > 0
        and (live == remaining or live % 320 == 0)
        and width in (live, physical),
        "DDR view cuts a word or has noncanonical tail padding",
    )
    return physical


def verify_views(device, sources, arg, dtype, resident=False):
    entries = [s for s in sources if s["logical_argument"] == arg]
    rows, total = 320, 5376
    # Reject transposes, permutations, or repeated logical columns with
    # matching shapes. Dynamically generated no-op K index views are OK.
    views = []
    for line in (device / "plan.mlir").read_text(encoding="utf8").splitlines():
        if f'producer = "input.{arg}"' not in line or 'layout = "checkpoint_region"' not in line:
            continue
        view = re.search(r'source_view = "([^"]*)"', line)
        require(view is not None, "missing external view")
        views.append(view[1])
    require(entries and len(views) == len(entries), "missing physical binding views")
    height = entries[0]["shape"][0]
    require(height == rows or (resident and height == 80), "unsupported column slice")
    cursor = 0
    for src in sorted(entries, key=lambda s: s["source_offset"]):
        offset = src["source_offset"]
        count = src["shape"][1]
        row, column = divmod(offset, total)
        require(
            set(src)
            == {"binding_index", "logical_argument", "shape", "dtype", "source_contiguous", "source_offset"}
            and src["shape"] == [height, count]
            and src["dtype"] == dtype
            and count > 0
            and offset == cursor
            and not src["source_contiguous"]
            and row % height == 0 and row + height <= rows,
            "unrecognized dynamic binding",
        )
        ddr_column_extent(column, count)
        basic = f"/columns@{row * total}:{total},{column},{count}"
        padded = (total + 319) // 320 * 320
        chained = (
            f"/columns@0:{total},0,{padded}/columns@0:{padded},{offset},{count}"
            f"/indices@{offset}:0,1,{rows*count}"
        )
        require(views.count(basic) + (views.count(chained) if height == rows else 0) == 1, ("unknown compiler input view", src))
        cursor = (row + height) * total if column + count >= total else cursor + count
    require(cursor == rows * total, "lost logical columns or excess padding")


def prepare(root, bundle, resident=False, retain_hidden=False):
    require(not retain_hidden or resident, "hidden retention requires resident links")
    skip = {}
    files = {}
    reference = []
    target = None
    for i, stage in enumerate(STAGES):
        base = root / stage
        device = base / "device"
        graph = load(device / "graph_plan.json")
        record = load(base / "compile.json")
        sources = graph["input_sources"]
        entries = (device / "inputs.txt").read_text().splitlines()
        require(
            record["package"] == sha(device / "model.ftlpum")
            and record["plan"] == sha(device / "plan.mlir")
            and len(sources) == len(entries),
            stage,
        )
        require([s["binding_index"] for s in sources] == list(range(len(entries))), "physical ordering")
        require(target is None or record["target"] == target, "mixed hardware profiles")
        target = record["target"]
        (output,) = graph["final_output_sources"]
        require(
            output["index"] == 0
            and output["shape"] == [320, 5376]
            and output["dtype"] == ("f32" if stage == "attention" else "bf16"),
            stage + " output",
        )
        edges = load(base / "edges.json")
        require({int(k): v["package"] for k, v in edges.items()} == EXPECTED[i], "broken data flow")
        for a, edge in edges.items():
            require(edge["output"] == 0 and 0 <= edge["package"] < i, "invalid data edge")
            verify_views(device, sources, int(a), reference[edge["package"]]["output_type"], resident)
        embedded = {rec["binding"] for rec in graph["weight_page_placements"]}
        lines = []
        bindings = []
        reuse = []
        if retain_hidden and stage in ("msa", "res1"):
            verify_views(device, sources, 0, "bf16", True)
            homes = {entry["name"]: entry for entry in graph["memory_resource_allocations"]}
        for src, path in zip(sources, entries):
            b = src["binding_index"]
            path = Path(path)
            key = str(src["logical_argument"])
            if key in edges:
                require(
                    b not in embedded and not any(path.read_bytes()), "activation must be a shape-only input"
                )
                item = edges[key]
                if resident:
                    row, col = divmod(src["source_offset"], 5376)
                    lines.append(f'@sram-columns:{item["package"]}:{item["output"]}:{row}:{col}')
                else:
                    lines.append(f'@ddr-columns:{item["package"]}:{item["output"]}:{src["source_offset"]}')
                bindings.append(dict(source=item, view=src))
            elif retain_hidden and stage == "res1" and key == "0":
                source, digest = skip.pop(src["source_offset"])
                placement = homes[f"graph.-2:{b}"]
                mask = {"east": 1, "west": 2, "both": 3}[placement["side"]]
                require(dict(src, binding_index=source["binding_index"]) == source
                        and digest == sha(path), "hidden input differs between the two consumers")
                lines.append(f'@sram-input:0:{source["binding_index"]}:{mask}')
                reuse.append(dict(package=0, source=source, view=src, mask=mask))
            elif b in embedded:
                lines.append("@embedded")
            else:
                filename = f"{stage}/input{b}.bin"
                if retain_hidden and stage == "msa" and key == "0":
                    require(src["shape"] == [320, 320], "unexpected hidden tile")
                    skip[src["source_offset"]] = (src, sha(path))
                files[filename] = path
                lines.append(filename)
        require(len(embedded) == lines.count("@embedded"), "unresolved model tensor")
        launch = base / "launch.txt"
        launch.write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")
        for artifact in ("model.ftlpum", "task0.ftlpu", "tasks.json", "graph_plan.json"):
            files[stage + "/" + artifact] = device / artifact
        files[stage + "/launch.txt"] = launch
        reference.append(
            dict(
                name=stage,
                **record,
                bindings=bindings,
                output_type=output["dtype"],
                pages=len(embedded),
                external_files=len(lines) - len(bindings) - len(embedded) - len(reuse),
                **({"input_reuse": reuse} if reuse else {}),
                stages=load(device / "tasks.json"),
            )
        )
    require(not skip and (not retain_hidden or len(reference[2].get("input_reuse", [])) == 17),
            "incomplete hidden input retention")
    manifest = dict(parts=reference, sources={name: sha(p) for name, p in files.items()})
    if resident:
        manifest["transport"] = "sram"
    path = root / "launch.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    files["launch.json"] = path
    if bundle:
        with tarfile.open(bundle, "w:gz", compresslevel=1) as archive:
            for name, path in files.items():
                archive.add(path, arcname=name, recursive=False)
    print(
        "Verified",
        len(reference),
        "packages",
        sum(len(p["bindings"]) + len(p.get("input_reuse", ())) for p in reference),
        "resident bindings" if resident else "DDR bindings",
        sum(p["external_files"] for p in reference),
        "external files",
    )
    if bundle:
        print(sha(bundle), bundle.stat().st_size)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--bundle", type=Path)
    cli.add_argument("--resident", action="store_true")
    cli.add_argument("--retain-hidden", action="store_true")
    a = cli.parse_args()
    prepare(a.root, a.bundle, a.resident, a.retain_hidden)
