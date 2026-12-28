"""Read-only verification of completed row requests against two CPU controls.

Run from the simulation directory. A disagreement with the hardware-order
control is fatal. The legacy control remains a separate comparison.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    h = sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def files(path):
    entries = []
    for line in path.read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        require(digest(Path(name)) == checksum, f"{name} changed")
        entries.append((Path(name), checksum))
    return entries


def verify(directory, reference, legacy):
    doc = json.loads((directory / "rows.json").read_bytes())
    root = directory / "rows.json.d"
    expected = json.loads(reference.read_bytes())
    old = json.loads(legacy.read_bytes())
    require(len(expected) == len(doc["requests"]) == len(old), "coverage")
    combined = sha256()
    records = []
    cursor = 0
    for i, r in enumerate(doc["requests"]):
        dest = directory / "actual" / f"request{i}"
        length = r["live_rows"] * doc["width"] * 2
        require(r["index"] == i and r["row"] == cursor and r["byte_count"] == length
                and r["byte_offset"] == cursor*doc["width"]*2, f"request {i} shape")
        cursor += r["live_rows"]
        used = files(dest / "program.sha256")
        require(len(used) == 4 and used[2][0].resolve() == (root / r["package"]).resolve()
                and used[3][0].resolve() == (root / r["package"]).with_name("task0.ftlpu").resolve(),
                f"request {i} program")
        inputs = files(dest / "inputs.sha256")
        original = (root / r["inputs"]).read_text().splitlines()
        require(len(original) == len(inputs) and all(
            Path(name.replace(chr(92), "/")).parts[-2:] == path.parts[-2:]
            for name, (path, _) in zip(original, inputs)), f"request {i} binding")
        log = (dest / "run.log").read_text()
        require("completed task 0 " in log and "host_operations=0" in log
                and "ICU export written" in (dest / "export.log").read_text(),
                f"request {i} execution")
        payload = (dest / "output0.bin").read_bytes()
        require(len(payload) == r["physical_rows"]*doc["width"]*2, f"request {i} size")
        actual = sha256(payload[:length]).hexdigest()
        require(actual == expected[i], f"request {i} numerical mismatch")
        combined.update(payload[:length])
        records.append(dict(index=i, live_rows=r["live_rows"], sha256=actual,
                            matches_legacy=actual == old[i], bindings=len(inputs),
                            runner=used[0][1], exporter=used[1][1], package=used[2][1],
                            task=used[3][1], linked=digest(dest/"task0/actual.runtime.ftlpu"),
                            pipeline=digest(dest/"runtime.pipeline.csv")))
    require(cursor == doc["rows"], "incomplete rows")
    require(len({(r["runner"], r["exporter"]) for r in records}) == 1, "mixed builds")
    return dict(output_sha256=combined.hexdigest(), rows=cursor, values=cursor*doc["width"],
                manifest=digest(directory/"rows.json"), reference=digest(reference),
                legacy=digest(legacy), requests=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--legacy", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(verify(args.directory, args.reference, args.legacy), indent=2))
