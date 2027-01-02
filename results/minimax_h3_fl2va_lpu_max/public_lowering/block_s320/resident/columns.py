"""Check CPU references, raw program identity and real issues on alternate widths."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

from h3_block_evidence import image_inventory, inspect_program, records, utilization, window
from h3_block_link import load, require, sha


def digests(path):
    return {name: digest for digest, name in (s.split() for s in path.read_text().splitlines())}


def clock(folder):
    def read(key):
        text = " ".join((folder / (key + ".utc")).read_text().split())
        fmt = "%a %b %d %I:%M:%S %p UTC %Y" if " AM " in text or " PM " in text else "%a %b %d %H:%M:%S UTC %Y"
        return datetime.strptime(text, fmt)

    start, finish = read("start"), read("finish")
    require(start < finish, "run did not finish")
    return dict(start=start.isoformat() + "Z", finish=finish.isoformat() + "Z",
                seconds=int((finish - start).total_seconds()))


def measure(name, local, remote, sources):
    compiled = local / "device"
    folder = remote / "actual"
    review = load(local / "review.json")
    files = [x for x in compiled.glob("input*.bin")]
    for item in files + [compiled / file for file in ("model.ftlpum", "task0.ftlpu", "tasks.json",
                                                      "plan.mlir", "graph_plan.json")] + [local / "golden.bin"]:
        require(sha(item) == sources[name + "/" + item.name], f"changed artifact {item.name}")
    order = [Path(line.replace("\\", "/")).name for line in (compiled / "inputs.txt").read_text().splitlines()]
    require(sorted(order) == sorted(p.name for p in files), "input count or order")
    encoded = ("\n".join(order) + "\n").encode()
    require(hashlib.sha256(encoded).hexdigest() == sources[name + "/inputs.txt"], "server input order")
    require(f"host_uploads={len(order)} host_downloads=1 host_operations=0" in (remote / "run.log").read_text(),
            "incomplete device invocation")
    actual = folder / "output0.bin"
    width = review["width"]
    require(actual.stat().st_size == 320 * width * 2 and sha(actual) == review["native_reference"]
            and actual.read_bytes() == (local / "golden.bin").read_bytes(), "output bit error")
    timing, signals = window(folder)
    (stage,) = load(compiled / "tasks.json")
    icu = folder / "task0" / "icu"
    program = inspect_program(name, icu, signals, stage, False)
    program.update(image_inventory(icu, name, stage, []))
    expected = ([(320, 255)] * 2 + [(1, 15), (192, 15), (1, 3), (1, 16383)] + [(320, 31)] * 5
                if name == "norm" else [(80, 63)] * 6)
    frames = [(int(c["repeat"]), int(c["active_mask"]), int(c["interval"]))
              for c in records(icu / "vxm_program.csv")]
    require(frames == [(n, mask, 1) for n, mask in expected]
            and program["isa"] == {"NVX2": len(expected)}, "unexpected active columns")
    require(not timing["pure_wait"] and not timing["mxm_slots"] and review["frames"] == len(expected),
            "unexpected weight transfer or compute program")
    return dict(width=width, compiler=review["compiler"], model=sha(compiled / "model.ftlpum"),
                input_files=len(files), runtime_image=sha(icu.parent / "actual.runtime.ftlpu"),
                trace=sha(folder / "runtime.pipeline.csv"), output=sha(actual), elements=320 * width,
                differing_bits=0, icu=program, timing=timing, wall=clock(remote),
                total=utilization(timing["ready"], 0, timing["vxm_slots"], 0),
                net=utilization(timing["net"], 0, timing["vxm_slots"], 0))


def audit(local, root, server):
    config = load(root / "build.json")
    sources = digests(root / "sources.sha256")
    require(config["files"] == {**sources, "sources.sha256": sha(root / "sources.sha256")}, "unmatched source inventory")
    report = dict(server=server, cmodel=config["cmodel"], software_parent=config["software_parent"],
                  binaries=digests(root / "binaries.sha256"), sources=sha(root / "sources.sha256"),
                  target=sources["cmodel/config/ftlpu-max-fifo32.json"])
    for part in ("norm", "quarter"):
        data = measure(part, local / part, root / part, sources)
        report[part] = data
        print(part, data["elements"], "values match", data["icu"]["vxm_frames"], "frames",
              data["total"]["cycles"], data["net"]["cycles"], data["wall"])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("compiled", "observed", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--server", required=True)
    args = p.parse_args()
    result = audit(args.compiled, args.observed, args.server)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
