"""Run the C++ compiler's immutable cold invocations with a real package runner.

Execution order within a request is exclusively the runner's. --jobs runs
independent simulations in parallel, never simultaneous work on one device.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def requests(manifest):
    doc = json.loads(manifest.read_bytes())
    require(doc["format"] == "ftlpu.row_program.v1" and doc["dtype"] == "bf16"
            and doc["status"] == "verified_static_only", "expected a compiled BF16 row program")
    root = manifest.parent / doc["root"]
    require(root == Path(str(manifest) + ".d"), "unexpected artifact directory")
    items = doc["requests"]
    next_row = 0
    for i, req in enumerate(items):
        physical, live = req["physical_rows"], req["live_rows"]
        require(req["index"] == i and req["row"] == next_row and 0 < live <= physical
                and req["inputs"] == f"request{i}/inputs.txt"
                and req["package"] == f"m{physical}/model.ftlpum"
                and req["byte_count"] == 2 * doc["width"] * live
                and req["byte_offset"] == 2 * doc["width"] * next_row,
                f"inconsistent request {i}")
        next_row += live
    require(next_row == doc["rows"] and next_row > 0, "incomplete logical input")
    return doc, root


def reference_digests(doc, reference):
    require(reference.stat().st_size == doc["rows"] * doc["width"] * 2,
            "wrong BF16 reference size")
    with reference.open("rb") as f:
        return [hashlib.sha256(f.read(q["byte_count"])).hexdigest() for q in doc["requests"]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--build", type=Path)
    p.add_argument("--outputs", type=Path)
    p.add_argument("--reference", type=Path, help="write reference hashes only")
    p.add_argument("--hashes", type=Path, required=True)
    args = p.parse_args()
    doc, root = requests(args.manifest.resolve())
    if args.reference:
        with args.hashes.open("x") as f:
            json.dump(reference_digests(doc, args.reference), f)
        return
    if not args.build or not args.outputs or args.jobs < 1:
        p.error("supply --build, --outputs and positive --jobs")
    expected = json.loads(args.hashes.read_bytes())
    require(len(expected) == len(doc["requests"]), "wrong expected hash count")
    run = Path(__file__).with_name("run_tile.sh")
    args.outputs.mkdir()
    for req in doc["requests"]:
        require((root / req["package"]).is_file() and (root / req["inputs"]).is_file(),
                "incomplete program tree")

    def verify(req):
        i = req["index"]
        dest = args.outputs / f"request{i}"
        result = subprocess.run(["bash", str(run), str(args.build),
                                 str((root / req["package"]).parent),
                                 str(root / req["inputs"]), str(dest)])
        require(result.returncode == 0, f"runner or ICU export failed for request {i}")
        data = (dest / "output0.bin").read_bytes()
        require(len(data) == req["physical_rows"] * doc["width"] * 2, f"request {i} output size")
        digest = hashlib.sha256(data[:req["byte_count"]]).hexdigest()
        require(digest == expected[i], f"request {i} BF16 mismatch")
        note = dict(index=i, live_rows=req["live_rows"], logical_sha256=digest)
        (dest / "checked.json").write_text(json.dumps(note))
        print(json.dumps(note), flush=True)
        return note

    # Finish every independent trace even if an earlier request failed.
    # An incomplete or failed run never publishes the aggregate.
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(verify, q) for q in doc["requests"]]
        checks = []
        failures = []
        for i, future in enumerate(futures):
            try:
                checks.append(future.result())
            except (OSError, ValueError, KeyError) as error:
                failures.append(f"request {i}: {error}")
        require(not failures, "\n".join(failures))
    (args.outputs / "checked.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(str(error))
